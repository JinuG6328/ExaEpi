/*! @file Utils.cpp
    \brief Contains function implementations for the #ExaEpi::Utils namespace
*/

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_CoordSys.H>
#include <AMReX_Geometry.H>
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
#ifdef AMREX_USE_GPU
        amrex::Abort("agent.daily_control requires a CPU build");
#else
        if (ParallelDescriptor::NProcs() != 1 || params.ic_type != ICType::Census || params.num_diseases != 1) {
            amrex::Abort("agent.daily_control requires one process and a single-disease Census simulation");
        }
        if (params.fast || params.weather_int > 0 || params.air_travel_int > 0) {
            amrex::Abort("agent.daily_control requires agent.fast=0 with weather and air travel disabled");
        }
#endif
    }
}

DailyPolicy ExaEpi::Utils::readDailyPolicy (int day, const TestParams& params) {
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

    std::set<std::string> seen;
    for (std::string field; command >> field;) {
        const auto eq = field.find('=');
        if (eq == std::string::npos) { amrex::Abort(error + "expected key=value, got " + field); }
        const auto key = field.substr(0, eq);
        const auto value = field.substr(eq + 1);
        if (!seen.insert(key == "travel_scale" ? "travel_prob" : key).second) {
            amrex::Abort(error + "duplicate control " + key);
        }
        if (key == "school_closed") {
            if (value != "0" && value != "1") { amrex::Abort(error + "school_closed must be 0 or 1"); }
            policy.school_closed = value == "1";
            continue;
        }
        std::istringstream input(value);
        double number = 0;
        if (!(input >> number) || !input.eof() || !std::isfinite(number) || number < 0 || number > 1) {
            amrex::Abort(error + "expected a number in [0,1] for " + key);
        }
        const auto v = static_cast<Real>(number);
        if (key == "work_scale") {
            policy.work_scale = v;
        } else if (key == "community_scale") {
            policy.community_scale = v;
        } else if (key == "neighborhood_scale") {
            policy.neighborhood_scale = v;
        } else if (key == "school_scale") {
            policy.school_scale = v;
        } else if (key == "isolation_day_0") {
            policy.isolation_day_0 = v;
        } else if (key == "travel_prob") {
            policy.travel_prob = v;
        } else if (key == "travel_scale") {
            if (!(params.random_travel_prob >= 0 && params.random_travel_prob <= 1)) {
                amrex::Abort(error + "travel_scale requires agent.random_travel_prob in [0,1]");
            }
            policy.travel_prob = v * params.random_travel_prob;
        } else {
            amrex::Abort(error + "unknown control " + key);
        }
    }
    if (seed != 0) { amrex::ResetRandomSeed(seed, seed); }
    return policy;
}
