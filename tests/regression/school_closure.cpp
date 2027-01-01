// CPU regressions for contact kernels, daily policies and random travel. All data are synthetic.
#include "AgentContainer.H"
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <array>
#include <cmath>
#include <iostream>
#include <iterator>
#include <sstream>

#if defined(AMREX_USE_GPU) || !defined(FAST_INTERACTIONS)
#error "This test requires a CPU build with FAST_INTERACTIONS"
#endif

namespace {
struct Person {
    int age, family, home, work, school, withdrawn, symptoms;
};

// Sources include children and adults with and without a school affiliation.
// Receivers span the same family, a different family in the same cluster,
// a separate cluster, and a withdrawn family member.
constexpr Person people[] = {
    {1, 0, 0, 0, 1, 0, SymptomStatus::symptomatic},
    {3, 0, 0, 1, 0, 0, SymptomStatus::presymptomatic},
    {3, 1, 0, 0, 1, 0, SymptomStatus::asymptomatic},
    {0, 1, 0, 1, 0, 0, SymptomStatus::symptomatic},
    {1, 0, 0, 1, 1, 1, SymptomStatus::asymptomatic},
    {3, 4, 1, 0, 0, 0, SymptomStatus::symptomatic},
    {1, 0, 0, 1, 0, 0, 0},
    {3, 0, 0, 0, 1, 0, 0},
    {0, 1, 0, 1, 1, 0, 0},
    {2, 1, 0, 1, 0, 0, 0},
    {1, 4, 1, 0, 1, 0, 0},
    {1, 0, 0, 0, 1, 1, 0},
};
constexpr int sources = 6;
constexpr int num_people = std::size(people);

enum class Model { home, home_neighborhood, work_neighborhood };

// Compute one pair from open-school rates, independently of the _SC tables
// and fast kernels' counts and overlap corrections.
double pairRate (Model model, const Person& src, const Person& dst, const DiseaseParm& p, bool closed) {
    const bool child = src.age < AgeGroups::a18to29;
    const bool receiver_child = dst.age < AgeGroups::a18to29;
    const bool affected = closed && src.school > 0;
    const bool withdrawn = src.withdrawn || dst.withdrawn;
    double rate;
    if (model == Model::home) {
        if (src.family == dst.family) {
            rate = child ? p.xmit_hh_child[dst.age] : p.xmit_hh_adult[dst.age];
            if (affected && (child || receiver_child)) { rate *= p.child_HH_closure; }
        } else {
            if (withdrawn || src.family / 4 != dst.family / 4) { return 0; }
            rate = child ? p.xmit_nc_child[dst.age] : p.xmit_nc_adult[dst.age];
            if (affected && (child || receiver_child)) { rate *= 1 - p.child_compliance; }
        }
    } else {
        if (withdrawn) { return 0; }
        const bool same = model == Model::home_neighborhood ? src.home == dst.home : src.work == dst.work;
        rate = same ? p.xmit_hood[dst.age] : p.xmit_comm[dst.age];
        if (affected && receiver_child) { rate *= 1 - p.child_compliance; }
    }
    if (src.symptoms != SymptomStatus::symptomatic) { rate *= p.asymp_relative_inf; }
    return (1 - p.vac_eff) * rate;
}

void runTest () {
    using namespace amrex;
    ParmParse overrides("disease_custom");
    overrides.add("child_compliance", Real(0.25));
    overrides.add("child_hh_closure", Real(1.25));

    const auto geom = getGeometry(1);
    const BoxArray ba(geom.Domain());
    const DistributionMapping dm(ba);
    AgentContainer agents(geom, dm, ba, 2, {"default", "custom"}, false, ExaEpi::ICType::Census);
    agents.comm_mf.define(ba, dm, 1, 0);
    agents.comm_mf.setVal(0);
    AMREX_ALWAYS_ASSERT(agents.getDiseaseParameters_h(0)->child_compliance == 0.5);
    AMREX_ALWAYS_ASSERT(agents.getDiseaseParameters_h(0)->child_HH_closure == 2);
    AMREX_ALWAYS_ASSERT(agents.getDiseaseParameters_h(1)->child_compliance == 0.25);
    AMREX_ALWAYS_ASSERT(agents.getDiseaseParameters_h(1)->child_HH_closure == 1.25);

    for (MFIter mfi = agents.MakeMFIter(0); mfi.isValid(); ++mfi) {
        auto& tile = agents.DefineAndReturnParticleTile(0, mfi);
        tile.resize(num_people);
        auto data = tile.getParticleTileData();
        for (int i = 0; i < num_people; ++i) {
            const auto& a = people[i];
            setAgentData(data, i, 0, 0, geom.CellSizeArray(), i + 1, 0, a.age, a.family, a.home, agents.numDiseases());
            data.m_idata[IntIdx::school_id][i] = a.school;
            data.m_idata[IntIdx::school_closed][i] = 0;
            data.m_idata[IntIdx::withdrawn][i] = a.withdrawn;
            data.m_idata[IntIdx::work_nborhood][i] = a.work;
            for (int d = 0; d < agents.numDiseases(); ++d) {
                data.m_runtime_idata[i0(d) + IntIdxDisease::status][i] = i < sources ? Status::infected : Status::never;
                data.m_runtime_idata[i0(d) + IntIdxDisease::symptomatic][i] = a.symptoms;
                data.m_runtime_rdata[r0(d) + RealIdxDisease::disease_counter][i] = i < sources ? 1 : 0;
            }
        }
    }

    using TileData = AgentContainer::ParticleTileType::ParticleTileDataType;
    using Particle = AgentContainer::ParticleType;
    InteractionModHome<AgentContainer, TileData, Particle> home(false);
    InteractionModHomeNborhood<AgentContainer, TileData, Particle> neighborhood(false);
    InteractionModWorkNborhood<AgentContainer, TileData, Particle> work(false);
    auto& tile = agents.GetParticles(0).begin()->second;
    MultiFab mask(ba, dm, 1, 0);
    mask.setVal(1);

    auto check = [&](bool closed) {
        AMREX_ALWAYS_ASSERT(agents.schoolsClosed() == closed);
        for (Model model : {Model::home, Model::home_neighborhood, Model::work_neighborhood}) {
            auto data = tile.getParticleTileData();
            for (int i = 0; i < num_people; ++i) {
                AMREX_ALWAYS_ASSERT(data.m_idata[IntIdx::school_closed][i] == (closed && people[i].school));
                for (int d = 0; d < agents.numDiseases(); ++d) {
                    data.m_runtime_rdata[r0(d) + RealIdxDisease::prob][i] = 1;
                }
            }
            switch (model) {
            case Model::home: home.interactAgents(agents, mask); break;
            case Model::home_neighborhood: neighborhood.interactAgents(agents, mask); break;
            case Model::work_neighborhood: work.interactAgents(agents, mask); break;
            }
            for (int d = 0; d < agents.numDiseases(); ++d) {
                const auto& p = *agents.getDiseaseParameters_h(d);
                for (int i = sources; i < num_people; ++i) {
                    double expected = 1;
                    for (int j = 0; j < sources; ++j) {
                        expected *= 1 - pairRate(model, people[j], people[i], p, closed);
                    }
                    const double actual = data.m_runtime_rdata[r0(d) + RealIdxDisease::prob][i];
                    if (!(std::abs(expected - actual) < 1.e-6)) {
                        Print() << "model=" << static_cast<int>(model) << " closed=" << closed << " disease=" << d
                                << " receiver=" << i << " expected=" << expected << " actual=" << actual << "\n";
                        Abort("Fast contact probability differs from the pairwise calculation");
                    }
                }
            }
        }
    };
    check(false);
    agents.schoolClosureStart();
    check(true);
    agents.schoolClosureStop();
    check(false);

    // Emulate loading per-particle flags into an open container, including
    // a previously cached zero maximum. No checkpoint I/O is needed.
    AMREX_ALWAYS_ASSERT(agents.getMaxGroup(IntIdx::school_closed) == 0);
    for (int i = 0; i < num_people; ++i) {
        tile.GetStructOfArrays().GetIntData(IntIdx::school_closed)[i] = people[i].school;
    }
    agents.restoreSchoolClosureState();
    check(true);
    Print() << "PASS: fast school-closure interactions, parameter overrides and flag restoration\n";
}

// Check even the age and school slots with no sampled contacts in the end-to-end test.
void testDailyRates () {
    using namespace amrex;
    ParmParse("disease_daily").add("p_trans", Real(0.5));
    const auto geom = getGeometry(1);
    const BoxArray ba(geom.Domain());
    const DistributionMapping dm(ba);
    AgentContainer agents(geom, dm, ba, 1, {"daily"}, false, ExaEpi::ICType::Census, true);
    auto values = [&](const DiseaseParm& p, int i) {
        return std::array{p.xmit_work, p.xmit_comm[i], p.xmit_hood[i], p.xmit_hh_adult[i], p.xmit_hh_child[i],
                          p.xmit_nc_adult[i], p.xmit_nc_child[i], p.xmit_school[i], p.xmit_school_a2c[i], p.xmit_school_c2a[i],
                          p.xmit_comm_SC[i], p.xmit_hood_SC[i], p.xmit_hh_adult_SC[i], p.xmit_hh_child_SC[i],
                          p.xmit_nc_adult_SC[i], p.xmit_nc_child_SC[i], agents.m_symptomatic_withdraw_compliance_day_0[i],
                          agents.m_symptomatic_withdraw_compliance_day_1[i], agents.m_symptomatic_withdraw_compliance_day_2[i]};
    };
    const auto* host = agents.getDiseaseParameters_h(0);
    std::array<decltype(values(*host, 0)), 6> baseline;
    for (int i = 0; i < 6; ++i) { baseline[i] = values(*host, i); }

    // Use exactly representable inputs. The age-specific onset values override preset I.
    std::stringstream commands;
    commands << "0 I 0 disease.xmit_work=0.125 disease.child_compliance=0.75 disease.child_hh_closure=1.5";
    int field = 0;
    for (auto key : {"disease.xmit_comm", "disease.xmit_hood", "disease.xmit_hh_adult", "disease.xmit_hh_child",
                     "disease.xmit_nc_adult", "disease.xmit_nc_child", "disease.xmit_school", "disease.xmit_school_a2c",
                     "disease.xmit_school_c2a", "agent.symptomatic_withdraw_compliance_day_0",
                     "agent.symptomatic_withdraw_compliance_day_1", "agent.symptomatic_withdraw_compliance_day_2"}) {
        commands << ' ' << key;
        ++field;
        for (int i = 0; i < 6; ++i) { commands << (i ? ',' : '=') << Real(field + i) / 32; }
    }
    commands << "\n1 N 0\n";
    auto* input = std::cin.rdbuf(commands.rdbuf());
    for (int day = 0; day < 2; ++day) {
        agents.applyDailyPolicy(ExaEpi::Utils::readDailyPolicy(day, {}));
        for (int i = 0; i < 6; ++i) {
            const auto rate = [i](int k) { return Real(k + i) / 64; }; // p_trans = 0.5
            const Real outside = i < AgeGroups::a18to29 ? 0.25_rt : 1.0_rt;
            const Real home = i < AgeGroups::a18to29 ? 1.5_rt : 1.0_rt;
            const std::array changed{0.0625_rt, rate(1), rate(2), rate(3), rate(4), rate(5), rate(6), rate(7), rate(8), rate(9),
                                     rate(1) * outside, rate(2) * outside, rate(3) * home, rate(4) * 1.5_rt, rate(5) * outside,
                                     rate(6) * 0.25_rt, 2 * rate(10), 2 * rate(11), 2 * rate(12)};
            const auto& expected = day == 0 ? changed : baseline[i];
            AMREX_ALWAYS_ASSERT(values(*host, i) == expected);
            AMREX_ALWAYS_ASSERT(values(*agents.getDiseaseParameters_d(0), i) == expected);
        }
    }
    std::cin.rdbuf(input);
    Print() << "PASS: daily age, school, closure and withdrawal rates and baseline restoration\n";
}

// Isolate one symptomatic agent and admit two others while everyone is already sheltered.
void testShelter () {
    using namespace amrex;
    ParmParse disease("disease_shelter");
    disease.addarr("hospitalization_days", Vector<Real>(AgeGroups::total, 1));
    disease.addarr("CHR", Vector<Real>(AgeGroups::total, 1));
    disease.addarr("CIC", Vector<Real>(AgeGroups::total, 0));
    disease.addarr("hospCVF", Vector<Real>{0, 0, 0, 0, 0, 1});
    const auto geom = getGeometry(2);
    const BoxArray ba(geom.Domain());
    const DistributionMapping dm(ba);
    AgentContainer agents(geom, dm, ba, 1, {"shelter"}, false, ExaEpi::ICType::Census);
    agents.m_symptomatic_withdraw_compliance_day_0 = {0, 0, 1, 0, 0, 0};
    MFPtrVec stats;
    stats.push_back(std::make_unique<MultiFab>(ba, dm, 5, 0));
    stats[0]->setVal(0);

    constexpr std::array ages{2, 3, 5, 4}; // Home recovery, discharge, death, uninfected worker.
    for (MFIter mfi = agents.MakeMFIter(0); mfi.isValid(); ++mfi) {
        auto& tile = agents.DefineAndReturnParticleTile(0, mfi);
        tile.resize(ages.size());
        auto data = tile.getParticleTileData();
        for (int i = 0; i < 4; ++i) {
            setAgentData(data, i, 0, 0, geom.CellSizeArray(), i + 1, 0, ages[i], i, 0, 1);
            data.m_idata[IntIdx::work_i][i] = 1;
            if (i == 3) { continue; }
            data.m_runtime_idata[IntIdxDisease::status][i] = Status::infected;
            data.m_runtime_idata[IntIdxDisease::symptomatic][i] = SymptomStatus::symptomatic;
            data.m_runtime_rdata[RealIdxDisease::incubation_period][i] = 1;
            data.m_runtime_rdata[RealIdxDisease::hospital_delay][i] = i == 0 ? 3 : 0;
            data.m_runtime_rdata[RealIdxDisease::infectious_period][i] = 2;
        }
    }
    agents.setShelter(1);
    agents.updateStatus(stats);
    agents.setShelter(0);
    auto data = agents.GetParticles(0).begin()->second.getParticleTileData();
    for (int i = 0; i < 4; ++i) {
        AMREX_ALWAYS_ASSERT(data.m_idata[IntIdx::withdrawn][i] == (i != 3));
        AMREX_ALWAYS_ASSERT(inHospital(i, data) == (i == 1 || i == 2));
    }
    agents.setShelter(1);
    agents.updateStatus(stats);
    constexpr std::array outcomes{Status::immune, Status::immune, Status::dead, Status::never};
    for (int i = 0; i < 4; ++i) {
        AMREX_ALWAYS_ASSERT(!inHospital(i, data) && data.m_runtime_idata[IntIdxDisease::status][i] == outcomes[i]);
        AMREX_ALWAYS_ASSERT(data.m_idata[IntIdx::withdrawn][i] == (i != 2));
    }
    agents.moveAgentsToWork();
    auto morning = agents.GetParticles(0).begin()->second.getParticleTileData();
    for (int i = 0; i < 4; ++i) {
        if (morning.m_idata[IntIdx::withdrawn][i]) {
            AMREX_ALWAYS_ASSERT(morning[i].pos(0) == 0.5_prt * geom.CellSize(0));
        }
    }
    agents.setShelter(0);
    for (int i = 0; i < 4; ++i) { AMREX_ALWAYS_ASSERT(morning.m_idata[IntIdx::withdrawn][i] == 0); }
    agents.setShelter(1);
    for (int i = 0; i < 4; ++i) {
        const bool alive = morning.m_runtime_idata[IntIdxDisease::status][i] != Status::dead;
        AMREX_ALWAYS_ASSERT(morning.m_idata[IntIdx::withdrawn][i] == alive);
    }
    Print() << "PASS: shelter, symptomatic isolation, hospital outcomes and commuting\n";
}

void testRandomTravel () {
    using namespace amrex;
    constexpr int communities = 4, count = 128;
    const auto geom = getGeometry(communities); // Four valid cells and two padding cells.
    const auto dx = geom.CellSizeArray();
    const BoxArray ba(geom.Domain());
    const DistributionMapping dm(ba);
    AgentContainer agents(geom, dm, ba, 1, {"default"}, false, ExaEpi::ICType::Census);
    for (MFIter mfi = agents.MakeMFIter(0); mfi.isValid(); ++mfi) {
        auto& tile = agents.DefineAndReturnParticleTile(0, mfi);
        tile.resize(count);
        auto data = tile.getParticleTileData();
        for (int i = 0; i < count; ++i) {
            const auto home = geom.Domain().atOffset(i % communities);
            setAgentData(data, i, home[0], home[1], dx, i + 1, 0, 3, i, 0, 1);
            data.m_idata[IntIdx::withdrawn][i] = 0;
            data.m_idata[IntIdx::weatherLookup][i] = 7;
        }
    }
    ResetRandomSeed(1701, 1701);
    for (int day = 0; day < 2; ++day) {
        agents.moveRandomTravel(1, communities);
        auto away = agents.GetParticles(0).begin()->second.getParticleTileData();
        std::array<bool, communities> visited{};
        for (int i = 0; i < count; ++i) {
            AMREX_ALWAYS_ASSERT(away.m_idata[IntIdx::random_travel][i] >= 0);
            const auto cell = getParticleCell(away, i, geom.ProbLoArray(), geom.InvCellSizeArray(), geom.Domain());
            const auto dest = geom.Domain().index(cell);
            AMREX_ALWAYS_ASSERT(geom.Domain().contains(cell) && dest >= 0 && dest < communities);
            visited[dest] = true;
            for (int d = 0; d < 2; ++d) {
                AMREX_ALWAYS_ASSERT(std::abs(away[i].pos(d) / dx[d] - cell[d] - 0.5) < 1.e-6);
            }
        }
        for (bool seen : visited) {
            AMREX_ALWAYS_ASSERT(seen);
        }
        agents.returnRandomTravel();
        auto back = agents.GetParticles(0).begin()->second.getParticleTileData();
        for (int i = 0; i < count; ++i) {
            AMREX_ALWAYS_ASSERT(back.m_idata[IntIdx::random_travel][i] == -1 && back.m_idata[IntIdx::weatherLookup][i] == 7);
            AMREX_ALWAYS_ASSERT(std::abs(back[i].pos(0) / dx[0] - back.m_idata[IntIdx::home_i][i] - 0.5) < 1.e-6);
            AMREX_ALWAYS_ASSERT(std::abs(back[i].pos(1) / dx[1] - back.m_idata[IntIdx::home_j][i] - 0.5) < 1.e-6);
        }
    }
    Print() << "PASS: random travel uses valid Census cell centers and restores home positions\n";
}
} // namespace

int main (int argc, char** argv) {
    amrex::Initialize(argc, argv);
    runTest();
    testDailyRates();
    testShelter();
    testRandomTravel();
    amrex::Finalize();
    return 0;
}
