/*! @file Utils.cpp
    \brief Contains function implementations for the #ExaEpi::Utils namespace
*/

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_CoordSys.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_IntVect.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Random.H>
#include <AMReX_RealBox.H>

#include "DemographicData.H"
#include "Utils.H"

#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>

using namespace amrex;
using namespace ExaEpi;

/*! \brief Read in test parameters in #ExaEpi::TestParams from input file */
void ExaEpi::Utils::getTestParams (TestParams& params, /*!< Test parameters */
                                   const std::string& prefix /*!< ParmParse prefix */) {
    ParmParse pp(prefix);

    pp.query("nsteps", params.nsteps);
    pp.query("plot_int", params.plot_int);
    pp.query("check_int", params.check_int);
    pp.query("random_travel_int", params.random_travel_int);
    pp.query("random_travel_prob", params.random_travel_prob);
    pp.query("air_travel_int", params.air_travel_int);
    pp.query("number_of_diseases", params.num_diseases);
    pp.query("weather_int", params.weather_int);
    pp.query("startdate", params.startdate);

    params.disease_names.resize(params.num_diseases);
    for (int d = 0; d < params.num_diseases; d++) {
        params.disease_names[d] = amrex::Concatenate("default", d, 2);
    }
    pp.queryarr("disease_names", params.disease_names, 0, params.num_diseases);

    if (params.weather_int > 0) { pp.get("weather_filename", params.weather_filename); }

    std::string ic_type = "urbanpop";
    pp.query("ic_type", ic_type);
    if (ic_type == "census") {
        params.ic_type = ICType::Census;
        pp.get("census_filename", params.census_filename);
        pp.get("workerflow_filename", params.workerflow_filename);
        if (params.air_travel_int > 0) {
            pp.get("air_traffic_filename", params.air_traffic_filename);
            pp.get("airports_filename", params.airports_filename);
        }
        params.max_box_size = 16;
    } else if (ic_type == "urbanpop") {
        params.ic_type = ICType::UrbanPop;
        pp.get("urbanpop_filename", params.urbanpop_filename);
        params.max_box_size = 16;
    } else {
        amrex::Abort("ic_type not recognized (currently supported 'census')");
    }

    pp.query("max_box_size", params.max_box_size);

    pp.query("aggregated_diag_int", params.aggregated_diag_int);
    if (params.aggregated_diag_int >= 0) {
        params.aggregated_diag_prefix = "cases";
        pp.get("aggregated_diag_prefix", params.aggregated_diag_prefix);
    }

    pp.query("restart", params.restart_chkfile);

    pp.query("shelter_start", params.shelter_start);
    pp.query("shelter_length", params.shelter_length);
    pp.query("shelter_compliance", params.shelter_compliance);
    if (params.shelter_start < -1 || params.shelter_length < 0 ||
        !(params.shelter_compliance >= 0 && params.shelter_compliance <= 1)) {
        amrex::Abort("Expected agent.shelter_start >= -1, agent.shelter_length >= 0 and agent.shelter_compliance in [0,1]");
    }

    pp.query("school_closure_start", params.school_closure_start);
    pp.query("school_closure_length", params.school_closure_length);

    pp.query("nborhood_size", params.nborhood_size);
    pp.query("workgroup_size", params.workgroup_size);

    Long seed = 0;
    bool reset_seed = pp.query("seed", seed);
    if (reset_seed) {
        ULong gpu_seed = (ULong)seed;
        ULong cpu_seed = (ULong)seed;
        amrex::ResetRandomSeed(cpu_seed, gpu_seed);
    }

    pp.query("fast", params.fast);
    pp.query("daily_control", params.daily_control);
    if (params.daily_control) {
        if (ParallelDescriptor::NProcs() != 1 || params.ic_type != ICType::Census || params.num_diseases != 1) {
            amrex::Abort("agent.daily_control requires one process and a single-disease Census simulation");
        }
        if (params.fast || params.weather_int > 0 || params.air_travel_int > 0) {
            amrex::Abort("agent.daily_control requires agent.fast=0 with weather and air travel disabled");
        }
    }
}

namespace {
double readNumber (const std::string& value, const std::string& field, bool multiplier = false) {
    std::istringstream input(value);
    double number = 0;
    if (!(input >> number) || !input.eof() || !std::isfinite(number) || number < 0 ||
        number > (multiplier ? std::numeric_limits<Real>::max() : 1.0)) {
        amrex::Abort(field + (multiplier ? " must be a finite nonnegative multiplier" : " must be in [0,1]"));
    }
    return number;
}

Real readRate (const std::string& value, const std::string& field, bool multiplier = false) {
    return static_cast<Real>(readNumber(value, field, multiplier));
}

DailyPolicy::Rates readRates (const std::string& value, const std::string& field) {
    DailyPolicy::Rates rates;
    std::istringstream input(value);
    std::string item;
    for (auto& rate : rates) {
        if (!std::getline(input, item, ',')) { amrex::Abort(field + " requires six comma-separated values"); }
        rate = readRate(item, field);
    }
    if (!input.eof()) { amrex::Abort(field + " requires six comma-separated values"); }
    return rates;
}

int readScheduleInt (const std::string& value, const std::string& field, int minimum = 1) {
    int number = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end || (number < minimum && !(minimum == 1 && number == -1))) {
        amrex::Abort(field +
                     (minimum == 1 ? " must be -1 or a positive integer" : " must be an integer >= " + std::to_string(minimum)));
    }
    return number;
}
} // namespace

DailyPolicy ExaEpi::Utils::readDailyPolicy (int day, const TestParams& params) {
    // Finish kernels on all streams before replacing device parameters or resetting the GPU RNG.
    Gpu::synchronize();
    std::cout << "READY " << day << std::endl;
    std::string line;
    if (!std::getline(std::cin, line)) { amrex::Abort("agent.daily_control: missing command for day " + std::to_string(day)); }

    // Parse one line per request so a missing field cannot consume tomorrow's command.
    std::istringstream command(line);
    std::string requested_day, preset, seed_text;
    const std::string error = "agent.daily_control day " + std::to_string(day) + ": ";
    if (!(command >> requested_day >> preset >> seed_text) || requested_day != std::to_string(day)) {
        amrex::Abort(error + "expected '<day> <N|C|W|I> <seed> [key=value ...]'");
    }
    int seed = 0;
    const auto end = seed_text.data() + seed_text.size();
    const auto result = std::from_chars(seed_text.data(), end, seed);
    if (result.ec != std::errc{} || result.ptr != end || seed < 0) { amrex::Abort(error + "expected seed 0..2147483647"); }

    DailyPolicy policy;
    if (preset == "C") {
        policy.community_scale = policy.neighborhood_scale = 0.25_rt;
    } else if (preset == "W") {
        policy.work_scale = 0;
    } else if (preset == "I") {
        policy.isolation_day_0 = 1;
    } else if (preset != "N") {
        amrex::Abort(error + "unknown preset " + preset);
    }

    int closure_start = params.school_closure_start;
    int closure_length = params.school_closure_length;
    int shelter_start = params.shelter_start;
    int shelter_length = params.shelter_length;
    double compliance = params.shelter_compliance;
    std::optional<bool> shelter_on;
    std::set<std::string> seen;
    for (std::string field; command >> field;) {
        const auto eq = field.find('=');
        if (eq == std::string::npos) { amrex::Abort(error + "expected key=value, got " + field); }
        const auto key = field.substr(0, eq);
        const auto value = field.substr(eq + 1);
        if (!seen.insert(key).second) { amrex::Abort(error + "duplicate control " + key); }
        const std::string context = error + key;
        if (key == "shelter_on") {
            if (value != "0" && value != "1") { amrex::Abort(context + " must be 0 or 1"); }
            shelter_on = value == "1";
        } else if (key == "shelter_compliance" || key == "agent.shelter_compliance") {
            compliance = readNumber(value, context);
        } else if (key == "agent.shelter_start") {
            shelter_start = readScheduleInt(value, context, -1);
        } else if (key == "agent.shelter_length") {
            shelter_length = readScheduleInt(value, context, 0);
        } else if (key == "school_closed") {
            if (value != "0" && value != "1") { amrex::Abort(error + "school_closed must be 0 or 1"); }
            policy.school_closed = value == "1";
        } else if (key == "work_scale") {
            policy.work_scale = readRate(value, context);
        } else if (key == "community_scale") {
            policy.community_scale = readRate(value, context);
        } else if (key == "neighborhood_scale") {
            policy.neighborhood_scale = readRate(value, context);
        } else if (key == "school_scale") {
            policy.school_scale = readRate(value, context);
        } else if (key == "isolation_day_0") {
            policy.isolation_day_0 = readRate(value, context);
        } else if (key == "travel_prob") {
            policy.travel_prob = readRate(value, context);
        } else if (key == "travel_scale") {
            if (!(params.random_travel_prob >= 0 && params.random_travel_prob <= 1)) {
                amrex::Abort(error + "travel_scale requires agent.random_travel_prob in [0,1]");
            }
            policy.travel_prob = readRate(value, context) * params.random_travel_prob;
        } else if (key == "disease.xmit_work") {
            policy.xmit_work = readRate(value, context);
        } else if (key == "disease.xmit_comm") {
            policy.xmit_comm = readRates(value, context);
        } else if (key == "disease.xmit_hood") {
            policy.xmit_hood = readRates(value, context);
        } else if (key == "disease.xmit_hh_adult") {
            policy.xmit_hh_adult = readRates(value, context);
        } else if (key == "disease.xmit_hh_child") {
            policy.xmit_hh_child = readRates(value, context);
        } else if (key == "disease.xmit_nc_adult") {
            policy.xmit_nc_adult = readRates(value, context);
        } else if (key == "disease.xmit_nc_child") {
            policy.xmit_nc_child = readRates(value, context);
        } else if (key == "disease.xmit_school") {
            policy.xmit_school = readRates(value, context);
        } else if (key == "disease.xmit_school_a2c") {
            policy.xmit_school_a2c = readRates(value, context);
        } else if (key == "disease.xmit_school_c2a") {
            policy.xmit_school_c2a = readRates(value, context);
        } else if (key == "agent.symptomatic_withdraw_compliance_day_0") {
            policy.withdrawal[0] = readRates(value, context);
        } else if (key == "agent.symptomatic_withdraw_compliance_day_1") {
            policy.withdrawal[1] = readRates(value, context);
        } else if (key == "agent.symptomatic_withdraw_compliance_day_2") {
            policy.withdrawal[2] = readRates(value, context);
        } else if (key == "agent.random_travel_int") {
            policy.random_travel_int = readScheduleInt(value, context);
        } else if (key == "agent.random_travel_prob") {
            policy.random_travel_prob = readRate(value, context);
        } else if (key == "agent.school_closure_start") {
            closure_start = readScheduleInt(value, context);
        } else if (key == "agent.school_closure_length") {
            closure_length = readScheduleInt(value, context, 0);
        } else if (key == "disease.child_compliance") {
            policy.child_compliance = readRate(value, context);
        } else if (key == "disease.child_hh_closure") {
            policy.child_hh_closure = readRate(value, context, true);
        } else {
            amrex::Abort(error + "unknown control " + key);
        }
    }
    const bool direct_rate = seen.count("shelter_compliance") != 0;
    if ((shelter_on || direct_rate) && (seen.count("agent.shelter_start") || seen.count("agent.shelter_length"))) {
        amrex::Abort(error + "choose either direct shelter controls or the agent.shelter_* window");
    }
    if (direct_rate && seen.count("agent.shelter_compliance")) { amrex::Abort(error + "duplicate shelter compliance"); }
    const bool scheduled = shelter_start >= 0 && day >= shelter_start && day - shelter_start < shelter_length;
    policy.shelter_compliance = shelter_on.value_or(direct_rate || scheduled) ? compliance : 0;
    if (seen.count("isolation_day_0") && policy.withdrawal[0]) {
        amrex::Abort(error + "choose either isolation_day_0 or agent.symptomatic_withdraw_compliance_day_0");
    }
    if ((seen.count("travel_prob") && seen.count("travel_scale")) ||
        (policy.travel_prob && (policy.random_travel_int || policy.random_travel_prob))) {
        amrex::Abort(error + "choose travel_prob, travel_scale or agent.random_travel_*");
    }
    if (seen.count("school_closed")) {
        if (seen.count("agent.school_closure_start") || seen.count("agent.school_closure_length")) {
            amrex::Abort(error + "choose either school_closed or agent.school_closure_*");
        }
    } else {
        // Evaluate the absolute window anew even after a one-day override or a checkpoint restart.
        policy.school_closed = closure_start > 0 && day >= closure_start && day - closure_start < closure_length;
    }
    if (seed != 0) { amrex::ResetRandomSeed(seed, seed); }
    return policy;
}
