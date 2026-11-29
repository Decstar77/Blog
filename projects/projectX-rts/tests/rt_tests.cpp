#include "core/rt_assets.h"
#include "core/rt_defs.h"
#include "core/rt_fixed.h"
#include "core/rt_memory.h"
#include "net/rt_lockstep.h"
#include "sim/rt_cmd.h"
#include "sim/rt_map.h"
#include "sim/rt_map_io.h"
#include "sim/rt_path.h"
#include "sim/rt_sim.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK( cond, msg )                                                    \
    do {                                                                      \
        if ( !( cond ) ) {                                                    \
            fprintf( stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg ); \
            return false;                                                     \
        }                                                                     \
    } while ( 0 )

/*
==========================
Test 1: Q16.16 Fixed-Point Math & Deterministic SimRng
==========================
*/
static bool test_fixed_and_rng() {
    Fixed a = fx_from_int( 12 );
    Fixed b = fx_from_int( 5 );
    CHECK( fx_to_int( fx_mul( a, b ) ) == 60, "fx_mul 12*5 == 60" );
    CHECK( fx_to_int( fx_div( fx_from_int( 100 ), fx_from_int( 4 ) ) ) == 25, "fx_div 100/4 == 25" );

    Fixed s = fx_sqrt( fx_from_int( 144 ) );
    CHECK( fx_round( s ) == 12, "fx_sqrt(144) == 12" );

    // Overflow-free large map distance (2000 px)
    FixVec2 p0 = fxv_int( 100, 100 );
    FixVec2 p1 = fxv_int( 1700, 1300 ); // dx=1600, dy=1200 => len=2000
    Fixed d = fxv_dist( p0, p1 );
    CHECK( fx_round( d ) == 2000, "fxv_dist 3-4-5 triangle 2000px exact" );

    FixVec2 n = fxv_normalize( p1 - p0 );
    Fixed nLen = fxv_len( n );
    CHECK( fx_abs( nLen - FX_UNIT ).raw < 4, "fxv_normalize unit length" );

    // Deterministic RNG repeatability
    SimRng r1 = {}, r2 = {};
    sim_rng_seed( r1, 987654u );
    sim_rng_seed( r2, 987654u );
    for ( int i = 0; i < 100; ++i ) {
        CHECK( sim_rng_next( r1 ) == sim_rng_next( r2 ), "SimRng identical sequences" );
    }
    return true;
}

/*
==========================
Test 2: Hybrid Flow-Field Pathfinding & Choke Navigation (24 mixed-radius units)
==========================
*/
static bool test_pathing_and_choke() {
    Arena perm = arena_create( MEGABYTES( 16 ) );
    Arena scratch = arena_create( MEGABYTES( 8 ) );
    SimState * sim = sim_create( perm );
    sim_init_skirmish( *sim, 101u, 2 );

    // Spawn 24 mixed units (8 Workers, 10 Marines, 6 Heavy Tanks) inside P1 main base
    EntityId group[24];
    int count = 0;
    for ( int i = 0; i < 8; ++i ) {
        group[count++] = sim_spawn_unit( *sim, Entity_Worker, 0, fxv_int( 380 + ( i % 4 ) * 22, 460 + ( i / 4 ) * 22 ) );
    }
    for ( int i = 0; i < 10; ++i ) {
        group[count++] = sim_spawn_unit( *sim, Entity_Marine, 0, fxv_int( 480 + ( i % 5 ) * 20, 460 + ( i / 5 ) * 20 ) );
    }
    for ( int i = 0; i < 6; ++i ) {
        group[count++] = sim_spawn_unit( *sim, Entity_Tank, 0, fxv_int( 380 + ( i % 3 ) * 34, 540 + ( i / 3 ) * 34 ) );
    }

    // Move across the main base choke to center plaza (tile ~28, 28 => 900, 900)
    FixVec2 dest = fxv_int( 900, 900 );
    SimCommand moveCmd = {};
    moveCmd.type = Cmd_Move;
    moveCmd.playerId = 0;
    moveCmd.targetX = dest.x.raw;
    moveCmd.targetY = dest.y.raw;
    moveCmd.entityCount = (uint16_t) count;
    for ( int i = 0; i < count; ++i ) {
        moveCmd.entities[i] = group[i];
    }

    sim_step( *sim, scratch, &moveCmd, 1 );
    for ( int t = 0; t < 450; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }

    int arrivedCount = 0;
    for ( int i = 0; i < count; ++i ) {
        const Entity * u = sim_get_entity( *sim, group[i] );
        CHECK( u != nullptr, "unit alive after choke transit" );
        Fixed d = fxv_dist( u->pos, dest );
        if ( fx_to_int( d ) < 160 ) {
            arrivedCount++;
        }
    }
    CHECK( arrivedCount == count, "all 24 mixed-radius units navigated through choke to destination" );

    arena_free( scratch );
    arena_free( perm );
    return true;
}

/*
==========================
Test 3: Economy, Gas Refinery, Tech Tree & Multi-Building Production
==========================
*/
static bool test_economy_and_production() {
    Arena perm = arena_create( MEGABYTES( 16 ) );
    Arena scratch = arena_create( MEGABYTES( 8 ) );
    SimState * sim = sim_create( perm );
    sim_init_skirmish( *sim, 202u, 2 );

    // Find P0's starting workers and mineral patches + geyser
    EntityId workers[4];
    int wCount = 0;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( sim->entities[i].alive && sim->entities[i].owner == 0 && sim->entities[i].kind == Entity_Worker ) {
            workers[wCount++] = sim_entity_id( *sim, i );
        }
    }
    CHECK( wCount == 4, "P0 starts with 4 workers" );

    // Order all 4 workers to harvest P0 minerals
    SimCommand harvestCmd = {};
    harvestCmd.type = Cmd_Harvest;
    harvestCmd.playerId = 0;
    harvestCmd.targetResourceIdx = 0; // first mineral patch
    harvestCmd.entityCount = (uint16_t) wCount;
    for ( int i = 0; i < wCount; ++i ) {
        harvestCmd.entities[i] = workers[i];
    }
    sim_step( *sim, scratch, &harvestCmd, 1 );

    // Run 450 ticks (22.5s) -> workers should mine minerals cleanly
    for ( int t = 0; t < 450; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }
    CHECK( sim->players[0].minerals >= 150, "workers harvested minerals (>=150M)" );

    // Give enough resources to test full tech chain quickly
    sim->players[0].minerals += 600;

    // Order Worker 0 to build Refinery on P0's geyser (at tile 15, 6)
    SimCommand buildRef = {};
    buildRef.type = Cmd_Build;
    buildRef.playerId = 0;
    buildRef.param = (uint8_t) Entity_Refinery;
    buildRef.targetX = 15;
    buildRef.targetY = 6;
    buildRef.entityCount = 1;
    buildRef.entities[0] = workers[0];

    // Order Worker 1 to build Supply Depot at (14, 10)
    SimCommand buildSup = {};
    buildSup.type = Cmd_Build;
    buildSup.playerId = 0;
    buildSup.param = (uint8_t) Entity_SupplyDepot;
    buildSup.targetX = 14;
    buildSup.targetY = 10;
    buildSup.entityCount = 1;
    buildSup.entities[0] = workers[1];

    // Order Worker 2 to build Barracks at (14, 13)
    SimCommand buildRax = {};
    buildRax.type = Cmd_Build;
    buildRax.playerId = 0;
    buildRax.param = (uint8_t) Entity_Barracks;
    buildRax.targetX = 14;
    buildRax.targetY = 13;
    buildRax.entityCount = 1;
    buildRax.entities[0] = workers[2];

    SimCommand bCmds[3] = { buildRef, buildSup, buildRax };
    sim_step( *sim, scratch, bCmds, 3 );

    // Step 500 ticks (25s): Refinery finishes & Worker 0 auto-harvests gas; Supply Depot & Barracks finish!
    for ( int t = 0; t < 500; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }

    CHECK( sim->players[0].supplyCap >= 18, "Supply Depot completed (+8 supply)" );
    CHECK( sim->players[0].gas > 0, "Refinery completed and worker harvested Vespene Gas" );
    CHECK( sim_has_prerequisite( *sim, 0, Entity_Factory ), "Barracks completed (unlocks Factory)" );

    // Now build Factory & train Marine from Barracks
    sim->players[0].gas += 200;
    sim->players[0].minerals += 400;

    EntityId raxId = ENTITY_ID_INVALID;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( sim->entities[i].alive && sim->entities[i].owner == 0 && sim->entities[i].kind == Entity_Barracks ) {
            raxId = sim_entity_id( *sim, i );
            break;
        }
    }
    CHECK( raxId.valid(), "Barracks entity found" );

    SimCommand trainMarine = {};
    trainMarine.type = Cmd_Train;
    trainMarine.playerId = 0;
    trainMarine.param = (uint8_t) Entity_Marine;
    trainMarine.entityCount = 1;
    trainMarine.entities[0] = raxId;

    SimCommand buildFac = {};
    buildFac.type = Cmd_Build;
    buildFac.playerId = 0;
    buildFac.param = (uint8_t) Entity_Factory;
    buildFac.targetX = 8;
    buildFac.targetY = 14;
    buildFac.entityCount = 1;
    buildFac.entities[0] = workers[2];

    SimCommand step2[2] = { trainMarine, buildFac };
    sim_step( *sim, scratch, step2, 2 );

    for ( int t = 0; t < 550; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }

    int marineCount = 0;
    EntityId facId = ENTITY_ID_INVALID;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim->entities[i];
        if ( e.alive && e.owner == 0 ) {
            if ( e.kind == Entity_Marine ) marineCount++;
            if ( e.kind == Entity_Factory && !e.underConstruction ) facId = sim_entity_id( *sim, i );
        }
    }
    CHECK( marineCount == 1, "Marine trained from Barracks" );
    CHECK( facId.valid(), "Factory constructed" );

    // Train Heavy Tank from Factory
    SimCommand trainTank = {};
    trainTank.type = Cmd_Train;
    trainTank.playerId = 0;
    trainTank.param = (uint8_t) Entity_Tank;
    trainTank.entityCount = 1;
    trainTank.entities[0] = facId;
    sim_step( *sim, scratch, &trainTank, 1 );

    for ( int t = 0; t < 400; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }

    int tankCount = 0;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( sim->entities[i].alive && sim->entities[i].owner == 0 && sim->entities[i].kind == Entity_Tank ) {
            tankCount++;
        }
    }
    CHECK( tankCount == 1, "Heavy Tank trained from Factory" );

    arena_free( scratch );
    arena_free( perm );
    return true;
}

/*
==========================
Test 4: Combat & Victory Detection
==========================
*/
static bool test_combat_and_victory() {
    Arena perm = arena_create( MEGABYTES( 16 ) );
    Arena scratch = arena_create( MEGABYTES( 8 ) );
    SimState * sim = sim_create( perm );
    sim_init_skirmish( *sim, 303u, 2 );

    FixVec2 p2Base = sim->players[1].startPos;
    // Spawn a P0 strike force (6 Marines + 4 Tanks) near P2 base and Attack-Move
    SimCommand atkCmd = {};
    atkCmd.type = Cmd_AttackMove;
    atkCmd.playerId = 0;
    atkCmd.targetX = p2Base.x.raw;
    atkCmd.targetY = p2Base.y.raw;

    for ( int i = 0; i < 6; ++i ) {
        FixVec2 sp = p2Base - fxv_int( 200 + ( i % 3 ) * 18, 160 + ( i / 3 ) * 18 );
        atkCmd.entities[atkCmd.entityCount++] = sim_spawn_unit( *sim, Entity_Marine, 0, sp );
    }
    for ( int i = 0; i < 4; ++i ) {
        FixVec2 sp = p2Base - fxv_int( 240 + ( i % 2 ) * 30, 210 + ( i / 2 ) * 30 );
        atkCmd.entities[atkCmd.entityCount++] = sim_spawn_unit( *sim, Entity_Tank, 0, sp );
    }

    sim_step( *sim, scratch, &atkCmd, 1 );
    for ( int t = 0; t < 600 && sim->winnerPlayer == -1; ++t ) {
        sim_step( *sim, scratch, nullptr, 0 );
    }

    CHECK( sim->winnerPlayer == 0, "P0 army destroyed P1 base and won match" );
    CHECK( sim->players[1].defeated, "P1 marked defeated" );

    arena_free( scratch );
    arena_free( perm );
    return true;
}

/*
==========================
Test 5: Bit-Exact Determinism across two independent SimStates
==========================
*/
static bool test_determinism() {
    Arena permA = arena_create( MEGABYTES( 16 ) );
    Arena permB = arena_create( MEGABYTES( 16 ) );
    Arena scratchA = arena_create( MEGABYTES( 8 ) );
    Arena scratchB = arena_create( MEGABYTES( 8 ) );

    SimState * simA = sim_create( permA );
    SimState * simB = sim_create( permB );
    sim_init_skirmish( *simA, 7777u, 2 );
    sim_init_skirmish( *simB, 7777u, 2 );

    CHECK( simA->lastStateHash == simB->lastStateHash, "initial hashes match" );

    // Spawn identical combat forces and run 600 ticks with identical commands
    for ( int i = 0; i < 8; ++i ) {
        sim_spawn_unit( *simA, Entity_Marine, 0, fxv_int( 600 + i * 16, 600 ) );
        sim_spawn_unit( *simB, Entity_Marine, 0, fxv_int( 600 + i * 16, 600 ) );
        sim_spawn_unit( *simA, Entity_Marine, 1, fxv_int( 1200 - i * 16, 1200 ) );
        sim_spawn_unit( *simB, Entity_Marine, 1, fxv_int( 1200 - i * 16, 1200 ) );
    }

    SimCommand cmd0 = {};
    cmd0.type = Cmd_AttackMove;
    cmd0.playerId = 0;
    cmd0.targetX = fx_from_int( 950 ).raw;
    cmd0.targetY = fx_from_int( 950 ).raw;

    SimCommand cmd1 = {};
    cmd1.type = Cmd_AttackMove;
    cmd1.playerId = 1;
    cmd1.targetX = fx_from_int( 950 ).raw;
    cmd1.targetY = fx_from_int( 950 ).raw;

    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( simA->entities[i].alive && simA->entities[i].kind == Entity_Marine ) {
            if ( simA->entities[i].owner == 0 ) {
                cmd0.entities[cmd0.entityCount++] = sim_entity_id( *simA, i );
            } else {
                cmd1.entities[cmd1.entityCount++] = sim_entity_id( *simA, i );
            }
        }
    }

    SimCommand cmds[2] = { cmd0, cmd1 };
    for ( int t = 0; t < 600; ++t ) {
        if ( t == 0 ) {
            sim_step( *simA, scratchA, cmds, 2 );
            sim_step( *simB, scratchB, cmds, 2 );
        } else {
            sim_step( *simA, scratchA, nullptr, 0 );
            sim_step( *simB, scratchB, nullptr, 0 );
        }
        CHECK( simA->lastStateHash == simB->lastStateHash, "bit-exact determinism on every tick" );
    }

    arena_free( scratchA );
    arena_free( scratchB );
    arena_free( permA );
    arena_free( permB );
    return true;
}

/*
==========================
Test 6: Live ENet Loopback Lockstep Sync (Host + Client over 127.0.0.1)
==========================
*/
static bool test_enet_lockstep_sync() {
    Arena permH = arena_create( MEGABYTES( 16 ) );
    Arena permC = arena_create( MEGABYTES( 16 ) );
    Arena scratchH = arena_create( MEGABYTES( 8 ) );
    Arena scratchC = arena_create( MEGABYTES( 8 ) );

    SimState * simH = sim_create( permH );
    SimState * simC = sim_create( permC );

    LockstepSession * hostLs = lockstep_create( permH );
    LockstepSession * clientLs = lockstep_create( permC );
    lockstep_init( *hostLs );
    lockstep_init( *clientLs );

    const uint16_t testPort = 17777;
    CHECK( lockstep_host_enet( *hostLs, testPort, 2 ), "ENet host bound port 17777" );
    CHECK( lockstep_join_enet( *clientLs, "127.0.0.1", testPort ), "ENet client initiated connect" );

    // Pump lobby handshake (max ~2s)
    bool connected = false;
    for ( int iter = 0; iter < 400; ++iter ) {
        lockstep_poll_network( *hostLs, *simH );
        lockstep_poll_network( *clientLs, *simC );
        if ( hostLs->playerCount == 2 && clientLs->phase == Lockstep_LobbyClientReady ) {
            connected = true;
            break;
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    }
    CHECK( connected, "ENet host & client completed lobby handshake" );

    CHECK( lockstep_host_start_match( *hostLs, *simH, 5555u ), "host started match" );

    bool clientStarted = false;
    for ( int iter = 0; iter < 200; ++iter ) {
        lockstep_poll_network( *hostLs, *simH );
        lockstep_poll_network( *clientLs, *simC );
        if ( clientLs->phase == Lockstep_Running ) {
            clientStarted = true;
            break;
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    }
    CHECK( clientStarted, "client received StartMatch and entered Lockstep_Running" );

    // Queue real commands on both Host (P0) and Client (P1)
    SimCommand hostHarvest = {};
    hostHarvest.type = Cmd_Harvest;
    hostHarvest.playerId = 0;
    hostHarvest.targetResourceIdx = 0;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( simH->entities[i].alive && simH->entities[i].owner == 0 && simH->entities[i].kind == Entity_Worker ) {
            hostHarvest.entities[hostHarvest.entityCount++] = sim_entity_id( *simH, i );
        }
    }
    lockstep_queue_command( *hostLs, hostHarvest );

    SimCommand clientMove = {};
    clientMove.type = Cmd_Move;
    clientMove.playerId = 1;
    clientMove.targetX = fx_from_int( 1024 ).raw;
    clientMove.targetY = fx_from_int( 1024 ).raw;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( simC->entities[i].alive && simC->entities[i].owner == 1 && simC->entities[i].kind == Entity_Worker ) {
            clientMove.entities[clientMove.entityCount++] = sim_entity_id( *simC, i );
        }
    }
    lockstep_queue_command( *clientLs, clientMove );

    // Run 50 lockstep turns (= 100 sim ticks) over real ENet UDP loopback
    const uint32_t targetTicks = 100;
    for ( int iter = 0; iter < 2000 && ( simH->tick < targetTicks || simC->tick < targetTicks ); ++iter ) {
        lockstep_poll_network( *hostLs, *simH );
        lockstep_poll_network( *clientLs, *simC );
        if ( simH->tick < targetTicks ) {
            lockstep_try_step( *hostLs, *simH, scratchH );
        }
        if ( simC->tick < targetTicks ) {
            lockstep_try_step( *clientLs, *simC, scratchC );
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
    }

    CHECK( simH->tick == targetTicks && simC->tick == targetTicks, "both ENet peers reached tick 100" );
    CHECK( !hostLs->desyncDetected && !clientLs->desyncDetected, "zero desync flags triggered" );
    CHECK( simH->lastStateHash == simC->lastStateHash, "final ENet Host and Client state hashes are bit-identical" );

    lockstep_shutdown( *clientLs );
    lockstep_shutdown( *hostLs );
    arena_free( scratchH );
    arena_free( scratchC );
    arena_free( permH );
    arena_free( permC );
    return true;
}

/*
==========================
Test 7: JSON Map Serialization Round-Trip & Sim Init Determinism
==========================
*/
static bool test_json_map_io() {
    MapAsset original = {};
    map_asset_make_test_map( original, 202u );

    std::string err;
    CHECK( map_asset_validate( original, &err ), "test MapAsset validates" );
    CHECK( original.unitCount > 0, "test map defines pre-placed Marines" );
    uint32_t origHash = map_asset_compute_hash( original );

    std::string mapPath = assets_path( "maps/test_map.json" );
    CHECK( map_asset_save_json( original, mapPath.c_str(), &err ), "map_asset_save_json succeeded" );

    MapAsset reloaded = {};
    CHECK( map_asset_load_json( mapPath.c_str(), reloaded, &err ), "map_asset_load_json succeeded" );

    CHECK( map_asset_compute_hash( reloaded ) == origHash, "reloaded map hash matches original" );
    CHECK( reloaded.startCount == original.startCount, "startCount matches" );
    CHECK( reloaded.resourceCount == original.resourceCount, "resourceCount matches" );
    CHECK( reloaded.unitCount == original.unitCount, "unitCount matches" );

    Arena perm1 = arena_create( MEGABYTES( 16 ) );
    Arena perm2 = arena_create( MEGABYTES( 16 ) );
    SimState * s1 = sim_create( perm1 );
    SimState * s2 = sim_create( perm2 );
    sim_init_from_map( *s1, original, 555u, 2 );
    sim_init_from_map( *s2, reloaded, 555u, 2 );
    CHECK( s1->lastStateHash == s2->lastStateHash, "sim_init_from_map produces bit-exact hash after JSON round-trip" );
    CHECK( s1->resourceCount == original.resourceCount, "sim spawned all map resources" );

    int marineCount = 0;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( s2->entities[i].alive && s2->entities[i].kind == Entity_Marine ) {
            marineCount++;
        }
    }
    CHECK( marineCount == (int) original.unitCount, "sim spawned all pre-placed Marines from test_map.json" );

    arena_free( perm1 );
    arena_free( perm2 );
    return true;
}

/*
==========================
==========================
*/
int main() {
    setvbuf( stdout, nullptr, _IONBF, 0 );
    struct TestCase {
        const char * name;
        bool ( *fn )();
    };

    TestCase tests[] = {
        { "Fixed-Point Math & Deterministic SimRng", test_fixed_and_rng },
        { "Hybrid Flow-Field Pathfinding & Choke Navigation", test_pathing_and_choke },
        { "Economy, Gas Refinery, Tech & Production", test_economy_and_production },
        { "Combat & Victory Detection", test_combat_and_victory },
        { "Bit-Exact 600-Tick Determinism", test_determinism },
        { "Live ENet Loopback Lockstep Sync", test_enet_lockstep_sync },
        { "JSON Map Serialization & Sim Load", test_json_map_io },
    };

    int passed = 0;
    int total = (int) ( sizeof( tests ) / sizeof( tests[0] ) );

    for ( int i = 0; i < total; ++i ) {
        printf( "[RUN ] %s...\n", tests[i].name );
        if ( tests[i].fn() ) {
            printf( "[PASS] %s\n", tests[i].name );
            passed++;
        } else {
            printf( "[FAIL] %s\n", tests[i].name );
        }
    }

    printf( "\nResult: %d / %d tests passed.\n", passed, total );
    return ( passed == total ) ? 0 : 1;
}
