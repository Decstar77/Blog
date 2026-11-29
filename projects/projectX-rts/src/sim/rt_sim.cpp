#include "sim/rt_sim.h"

#include <cstring>

static constexpr int32_t HARVEST_MINE_TICKS = 32; // 1.6s
static constexpr int32_t HARVEST_CARGO_AMOUNT = 8;

/*
==========================
==========================
*/
static void sim_emit_event( SimState & sim, SimEventKind kind, uint8_t owner, FixVec2 pos ) {
    SimEvent & ev = sim.events[sim.eventWriteIdx % MAX_SIM_EVENTS];
    ev.kind = kind;
    ev.owner = owner;
    ev.pos = pos;
    ev.tick = sim.tick;
    sim.eventWriteIdx++;
}

/*
==========================
==========================
*/
Entity * sim_get_entity( SimState & sim, EntityId id ) {
    if ( !id.valid() || id.index >= MAX_ENTITIES ) {
        return nullptr;
    }
    Entity & e = sim.entities[id.index];
    if ( !e.alive || e.gen != id.gen ) {
        return nullptr;
    }
    return &e;
}

/*
==========================
==========================
*/
const Entity * sim_get_entity( const SimState & sim, EntityId id ) {
    if ( !id.valid() || id.index >= MAX_ENTITIES ) {
        return nullptr;
    }
    const Entity & e = sim.entities[id.index];
    if ( !e.alive || e.gen != id.gen ) {
        return nullptr;
    }
    return &e;
}

/*
==========================
==========================
*/
EntityId sim_entity_id( const SimState & sim, int32_t index ) {
    if ( index < 0 || index >= MAX_ENTITIES || !sim.entities[index].alive ) {
        return ENTITY_ID_INVALID;
    }
    return { (uint16_t) index, sim.entities[index].gen };
}

/*
==========================
==========================
*/
static int32_t sim_alloc_entity_slot( SimState & sim ) {
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( !sim.entities[i].alive ) {
            return i;
        }
    }
    return -1;
}

/*
==========================
==========================
*/
static void sim_recalc_supply( SimState & sim ) {
    for ( int32_t p = 0; p < MAX_PLAYERS; ++p ) {
        sim.players[p].supplyUsed = 0;
        sim.players[p].supplyCap = 0;
    }

    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive || e.owner >= MAX_PLAYERS ) {
            continue;
        }
        const EntityDef & def = entity_def( e.kind );
        sim.players[e.owner].supplyUsed += def.supplyCost;
        if ( def.isBuilding && !e.underConstruction ) {
            sim.players[e.owner].supplyCap += def.supplyProvided;
        }
        // Account for supply of units currently queued? Classic BW only deducts when training starts or spawns;
        // let's count currently-training head slot so you can't over-queue past supply cap.
        if ( def.isBuilding && !e.underConstruction && e.trainCount > 0 ) {
            for ( uint8_t q = 0; q < e.trainCount; ++q ) {
                sim.players[e.owner].supplyUsed += entity_def( e.trainQueue[q] ).supplyCost;
            }
        }
    }

    for ( int32_t p = 0; p < MAX_PLAYERS; ++p ) {
        if ( sim.players[p].supplyCap > MAX_SUPPLY_CAP ) {
            sim.players[p].supplyCap = MAX_SUPPLY_CAP;
        }
    }
}

/*
==========================
==========================
*/
EntityId sim_spawn_unit( SimState & sim, EntityKind kind, uint8_t owner, FixVec2 pos ) {
    int32_t idx = sim_alloc_entity_slot( sim );
    if ( idx < 0 ) {
        return ENTITY_ID_INVALID;
    }

    uint16_t nextGen = sim.entities[idx].gen + 1;
    if ( nextGen == 0 ) {
        nextGen = 1;
    }

    Entity & e = sim.entities[idx];
    memset( &e, 0, sizeof( Entity ) );
    e.alive = true;
    e.gen = nextGen;
    e.kind = kind;
    e.owner = owner;
    e.pos = pos;
    e.prevPos = pos;
    e.facing = 2;
    e.hp = entity_def( kind ).maxHp;
    e.flowSlot = -1;
    e.lastResourceIdx = RESOURCE_IDX_INVALID;
    e.geyserResourceIdx = RESOURCE_IDX_INVALID;
    e.rallyResourceIdx = RESOURCE_IDX_INVALID;

    sim_recalc_supply( sim );
    return { (uint16_t) idx, nextGen };
}

/*
==========================
==========================
*/
EntityId sim_spawn_building( SimState & sim, EntityKind kind, uint8_t owner, int32_t bx, int32_t by, bool underConstruction, uint16_t geyserIdx ) {
    int32_t idx = sim_alloc_entity_slot( sim );
    if ( idx < 0 ) {
        return ENTITY_ID_INVALID;
    }

    const EntityDef & def = entity_def( kind );
    uint16_t nextGen = sim.entities[idx].gen + 1;
    if ( nextGen == 0 ) {
        nextGen = 1;
    }

    Entity & e = sim.entities[idx];
    memset( &e, 0, sizeof( Entity ) );
    e.alive = true;
    e.gen = nextGen;
    e.kind = kind;
    e.owner = owner;
    e.buildX = bx;
    e.buildY = by;
    e.pos = map_build_to_world_center( bx, by, def.tileW, def.tileH );
    e.prevPos = e.pos;
    e.underConstruction = underConstruction;
    e.buildProgressTicks = underConstruction ? 0 : def.buildTicks;
    e.hp = underConstruction ? ( def.maxHp / 10 + 1 ) : def.maxHp;
    e.flowSlot = -1;
    e.geyserResourceIdx = geyserIdx;
    e.lastResourceIdx = RESOURCE_IDX_INVALID;
    e.rallyResourceIdx = RESOURCE_IDX_INVALID;
    e.rallyPos = fxv( e.pos.x, e.pos.y + fx_from_int( (int32_t) def.tileH * BUILD_TILE_PX / 2 + 32 ) );

    if ( geyserIdx != RESOURCE_IDX_INVALID && geyserIdx < sim.resourceCount ) {
        sim.resources[geyserIdx].refineryId = { (uint16_t) idx, nextGen };
    } else {
        map_stamp_footprint( sim.map, bx, by, def.tileW, def.tileH, true );
    }

    // Push any units overlapping the newly stamped building footprint cleanly outside
    Fixed halfW = fx_from_int( (int32_t) def.tileW * BUILD_TILE_PX / 2 + 4 );
    Fixed halfH = fx_from_int( (int32_t) def.tileH * BUILD_TILE_PX / 2 + 4 );
    for ( int32_t uIdx = 0; uIdx < MAX_ENTITIES; ++uIdx ) {
        Entity & u = sim.entities[uIdx];
        if ( !u.alive || entity_def( u.kind ).isBuilding ) {
            continue;
        }
        Fixed r = fx_from_int( entity_def( u.kind ).radiusPx );
        Fixed dx = u.pos.x - e.pos.x;
        Fixed dy = u.pos.y - e.pos.y;
        Fixed minX = halfW + r;
        Fixed minY = halfH + r;
        if ( fx_abs( dx ) < minX && fx_abs( dy ) < minY ) {
            Fixed penX = minX - fx_abs( dx );
            Fixed penY = minY - fx_abs( dy );
            if ( penX < penY ) {
                u.pos.x += ( dx.raw >= 0 ? penX : -penX );
            } else {
                u.pos.y += ( dy.raw >= 0 ? penY : -penY );
            }
        }
    }

    sim_recalc_supply( sim );
    return { (uint16_t) idx, nextGen };
}

/*
==========================
==========================
*/
static void sim_add_resource( SimState & sim, ResourceKind kind, int32_t bx, int32_t by, int32_t amount ) {
    if ( sim.resourceCount >= MAX_RESOURCES ) {
        return;
    }
    ResourceNode & r = sim.resources[sim.resourceCount++];
    memset( &r, 0, sizeof( ResourceNode ) );
    r.active = true;
    r.kind = kind;
    r.buildX = bx;
    r.buildY = by;
    r.tileW = ( kind == Resource_Mineral ) ? 2 : 4;
    r.tileH = ( kind == Resource_Mineral ) ? 1 : 2;
    r.pos = map_build_to_world_center( bx, by, r.tileW, r.tileH );
    r.amount = amount;
    r.refineryId = ENTITY_ID_INVALID;
    r.harvesterId = ENTITY_ID_INVALID;

    map_stamp_footprint( sim.map, bx, by, r.tileW, r.tileH, true );
}

/*
==========================
==========================
*/
static void sim_spawn_base_resources( SimState & sim, int32_t ccX, int32_t ccY, bool flipBottomRight ) {
    // Brood War-style tight 3-tile gap mineral arc around CC at (9..12, 9..11)
    const int32_t mCoords[8][2] = {
        { 4, 7 }, { 4, 9 }, { 4, 11 }, { 4, 13 },
        { 6, 5 }, { 8, 5 }, { 10, 5 }, { 12, 5 },
    };
    const int32_t natCoords[6][2] = {
        { 25, 3 }, { 27, 3 }, { 29, 3 }, { 31, 3 }, { 33, 4 }, { 33, 6 }
    };

    if ( !flipBottomRight ) {
        for ( int32_t i = 0; i < 8; ++i ) {
            sim_add_resource( sim, Resource_Mineral, mCoords[i][0], mCoords[i][1], 1500 );
        }
        // Vespene Geyser 2 tiles to the upper-right of P1 CC
        sim_add_resource( sim, Resource_Geyser, 15, 6, 2500 );

        // Natural expansion minerals + geyser
        for ( int32_t i = 0; i < 6; ++i ) {
            sim_add_resource( sim, Resource_Mineral, natCoords[i][0], natCoords[i][1], 1500 );
        }
        sim_add_resource( sim, Resource_Geyser, 24, 6, 2500 );
    } else {
        // Mirrored bottom-right for P2
        for ( int32_t i = 0; i < 8; ++i ) {
            int32_t mx = MAP_BUILD_W - 2 - mCoords[i][0];
            int32_t my = MAP_BUILD_H - 1 - mCoords[i][1];
            sim_add_resource( sim, Resource_Mineral, mx, my, 1500 );
        }
        sim_add_resource( sim, Resource_Geyser, MAP_BUILD_W - 4 - 15, MAP_BUILD_H - 2 - 6, 2500 );

        for ( int32_t i = 0; i < 6; ++i ) {
            int32_t mx = MAP_BUILD_W - 2 - natCoords[i][0];
            int32_t my = MAP_BUILD_H - 1 - natCoords[i][1];
            sim_add_resource( sim, Resource_Mineral, mx, my, 1500 );
        }
        sim_add_resource( sim, Resource_Geyser, MAP_BUILD_W - 4 - 24, MAP_BUILD_H - 2 - 6, 2500 );
    }
    (void) ccX;
    (void) ccY;
}

/*
==========================
==========================
*/
SimState * sim_create( Arena & permArena ) {
    SimState * sim = arena_push<SimState>( permArena );
    flow_cache_init( sim->pathCache, permArena );
    return sim;
}

/*
==========================
==========================
*/
void sim_init_skirmish( SimState & sim, uint32_t seed, uint8_t playerCount ) {
    FlowFieldSlot * savedSlots = sim.pathCache.slots;
    memset( &sim, 0, sizeof( SimState ) );
    sim.pathCache.slots = savedSlots;
    flow_cache_clear( sim.pathCache );

    sim_rng_seed( sim.rng, seed );
    sim.playerCount = playerCount < 2 ? 2 : ( playerCount > MAX_PLAYERS ? MAX_PLAYERS : playerCount );
    sim.winnerPlayer = -1;
    sim.nextGroupMoveId = 1;

    map_init_skirmish_2p( sim.map, sim.rng );

    // Place symmetrical resources
    sim_spawn_base_resources( sim, 9, 9, false );
    sim_spawn_base_resources( sim, MAP_BUILD_W - 13, MAP_BUILD_H - 12, true );

    // Initialize players and spawn starting bases (CC + 4 Workers each)
    const int32_t baseX[2] = { 9, MAP_BUILD_W - 13 };
    const int32_t baseY[2] = { 9, MAP_BUILD_H - 12 };

    for ( uint8_t p = 0; p < sim.playerCount && p < 2; ++p ) {
        PlayerState & ps = sim.players[p];
        ps.active = true;
        ps.defeated = false;
        ps.minerals = 50;
        ps.gas = 0;

        EntityId ccId = sim_spawn_building( sim, Entity_CommandCenter, p, baseX[p], baseY[p], false );
        Entity * cc = sim_get_entity( sim, ccId );
        ps.startPos = cc->pos;

        // Rally CC toward nearest mineral patch or front
        if ( p == 0 ) {
            cc->rallyPos = fxv( cc->pos.x + fx_from_int( 80 ), cc->pos.y + fx_from_int( 80 ) );
        } else {
            cc->rallyPos = fxv( cc->pos.x - fx_from_int( 80 ), cc->pos.y - fx_from_int( 80 ) );
        }

        // Spawn 4 workers neatly below/above CC
        int32_t dirY = ( p == 0 ) ? 1 : -1;
        for ( int32_t w = 0; w < 4; ++w ) {
            FixVec2 wp = fxv(
                cc->pos.x + fx_from_int( ( w - 1 ) * 22 - 11 ),
                cc->pos.y + fx_from_int( dirY * 68 )
            );
            sim_spawn_unit( sim, Entity_Worker, p, wp );
        }
    }

    sim_recalc_supply( sim );
    sim.lastStateHash = sim_compute_hash( sim );
}

/*
==========================
Initialize a match from a loaded JSON MapAsset
==========================
*/
void sim_init_from_map( SimState & sim, const MapAsset & asset, uint32_t seed, uint8_t playerCount ) {
    FlowFieldSlot * savedSlots = sim.pathCache.slots;
    memset( &sim, 0, sizeof( SimState ) );
    sim.pathCache.slots = savedSlots;
    flow_cache_clear( sim.pathCache );

    sim_rng_seed( sim.rng, seed );
    uint8_t maxStarts = asset.startCount > 0 ? asset.startCount : 2;
    if ( playerCount < 2 ) playerCount = 2;
    if ( playerCount > MAX_PLAYERS ) playerCount = MAX_PLAYERS;
    if ( playerCount > maxStarts ) playerCount = maxStarts;
    sim.playerCount = playerCount;
    sim.winnerPlayer = -1;
    sim.nextGroupMoveId = 1;

    map_asset_apply_to_sim_map( asset, sim.map );

    for ( uint16_t i = 0; i < asset.resourceCount && i < MAX_RESOURCES; ++i ) {
        const MapResourceDef & r = asset.resources[i];
        sim_add_resource( sim, r.kind, r.buildX, r.buildY, r.amount );
    }

    int32_t mapCenterX = MAP_WORLD_W / 2;
    int32_t mapCenterY = MAP_WORLD_H / 2;

    for ( uint8_t i = 0; i < asset.startCount && i < sim.playerCount; ++i ) {
        const MapStartDef & st = asset.starts[i];
        uint8_t p = ( st.player < MAX_PLAYERS ) ? st.player : i;
        PlayerState & ps = sim.players[p];
        ps.active = true;
        ps.defeated = false;
        ps.minerals = 50;
        ps.gas = 0;

        EntityId ccId = sim_spawn_building( sim, Entity_CommandCenter, p, st.buildX, st.buildY, false );
        Entity * cc = sim_get_entity( sim, ccId );
        if ( !cc ) {
            continue;
        }
        ps.startPos = cc->pos;

        int32_t dirX = ( fx_to_int( cc->pos.x ) < mapCenterX ) ? 1 : -1;
        int32_t dirY = ( fx_to_int( cc->pos.y ) < mapCenterY ) ? 1 : -1;
        cc->rallyPos = fxv( cc->pos.x + fx_from_int( dirX * 80 ), cc->pos.y + fx_from_int( dirY * 80 ) );

        for ( int32_t w = 0; w < 4; ++w ) {
            FixVec2 wp = fxv(
                cc->pos.x + fx_from_int( ( w - 1 ) * 22 - 11 ),
                cc->pos.y + fx_from_int( dirY * 68 )
            );
            sim_spawn_unit( sim, Entity_Worker, p, wp );
        }
    }

    for ( uint16_t i = 0; i < asset.unitCount && i < MAX_MAP_UNITS; ++i ) {
        const MapUnitDef & u = asset.units[i];
        if ( entity_kind_is_unit( u.kind ) && u.player < MAX_PLAYERS ) {
            FixVec2 wp = map_build_to_world_center( u.buildX, u.buildY, 1, 1 );
            sim_spawn_unit( sim, u.kind, u.player, wp );
        }
    }

    sim_recalc_supply( sim );
    sim.lastStateHash = sim_compute_hash( sim );
}

/*
==========================
==========================
*/
bool sim_has_prerequisite( const SimState & sim, uint8_t playerId, EntityKind kind ) {
    EntityKind req = entity_def( kind ).prerequisite;
    if ( req == Entity_None ) {
        return true;
    }
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( e.alive && e.owner == playerId && e.kind == req && !e.underConstruction ) {
            return true;
        }
    }
    return false;
}

/*
==========================
==========================
*/
int32_t sim_find_geyser_at( const SimState & sim, int32_t bx, int32_t by ) {
    for ( uint16_t i = 0; i < sim.resourceCount; ++i ) {
        const ResourceNode & r = sim.resources[i];
        if ( !r.active || r.kind != Resource_Geyser ) {
            continue;
        }
        // Check if requested tile overlaps the geyser footprint
        if ( bx >= r.buildX - 2 && bx < r.buildX + (int32_t) r.tileW + 1 &&
             by >= r.buildY - 1 && by < r.buildY + (int32_t) r.tileH + 1 ) {
            return (int32_t) i;
        }
    }
    return -1;
}

/*
==========================
==========================
*/
bool sim_can_place_building( const SimState & sim, uint8_t playerId, EntityKind kind, int32_t bx, int32_t by, uint16_t * outGeyserIdx ) {
    if ( !entity_kind_is_building( kind ) || playerId >= sim.playerCount ) {
        return false;
    }
    if ( !sim_has_prerequisite( sim, playerId, kind ) ) {
        return false;
    }
    const EntityDef & def = entity_def( kind );

    if ( def.requiresGeyser ) {
        int32_t gIdx = sim_find_geyser_at( sim, bx, by );
        if ( gIdx < 0 ) {
            return false;
        }
        const ResourceNode & g = sim.resources[gIdx];
        if ( g.refineryId.valid() && sim_get_entity( sim, g.refineryId ) != nullptr ) {
            return false;
        }
        if ( outGeyserIdx ) {
            *outGeyserIdx = (uint16_t) gIdx;
        }
        return true;
    }

    if ( !map_can_place_building( sim.map, bx, by, def.tileW, def.tileH ) ) {
        return false;
    }

    // Disallow placing directly on top of enemy units
    FixVec2 center = map_build_to_world_center( bx, by, def.tileW, def.tileH );
    Fixed halfW = fx_from_int( (int32_t) def.tileW * BUILD_TILE_PX / 2 );
    Fixed halfH = fx_from_int( (int32_t) def.tileH * BUILD_TILE_PX / 2 );
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive || e.owner == playerId || entity_def( e.kind ).isBuilding ) {
            continue;
        }
        if ( fx_abs( e.pos.x - center.x ) < halfW + fx_from_int( 8 ) &&
             fx_abs( e.pos.y - center.y ) < halfH + fx_from_int( 8 ) ) {
            return false;
        }
    }

    return true;
}

/*
==========================
Order queue helpers
==========================
*/
static void entity_clear_orders( Entity & e ) {
    e.orderCount = 0;
    e.flowSlot = -1;
    e.path.count = 0;
    e.path.current = 0;
    e.stuckTicks = 0;
    e.harvestTimer = 0;
}

static void entity_push_order( Entity & e, const UnitOrder & ord, bool append ) {
    if ( !append ) {
        entity_clear_orders( e );
        e.arrivedGroupId = 0;
        e.arrivedHoldTicks = 0;
    }
    if ( e.orderCount < MAX_ORDER_QUEUE ) {
        e.orders[e.orderCount++] = ord;
    }
}

static void entity_pop_order( Entity & e ) {
    if ( e.orderCount == 0 ) {
        return;
    }
    for ( uint8_t i = 1; i < e.orderCount; ++i ) {
        e.orders[i - 1] = e.orders[i];
    }
    e.orderCount--;
    e.flowSlot = -1;
    e.path.count = 0;
    e.path.current = 0;
    e.stuckTicks = 0;
    e.repathCooldown = 0;
}

/*
==========================
Find nearest completed drop-off Command Center for a player
==========================
*/
static EntityId sim_find_nearest_dropoff( const SimState & sim, uint8_t owner, FixVec2 fromPos ) {
    EntityId best = ENTITY_ID_INVALID;
    int64_t bestDistSq = 0x7FFFFFFFFFFFFFFFLL;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive || e.owner != owner || e.underConstruction ) {
            continue;
        }
        if ( !entity_def( e.kind ).isDropOff ) {
            continue;
        }
        int64_t dsq = fxv_dist_sq_i64( fromPos, e.pos );
        if ( dsq < bestDistSq ) {
            bestDistSq = dsq;
            best = { (uint16_t) i, e.gen };
        }
    }
    return best;
}

/*
==========================
Find nearest open mineral patch near a position (smart mineral spread)
==========================
*/
static uint16_t sim_find_nearby_mineral( const SimState & sim, FixVec2 nearPos, uint16_t preferIdx, EntityId workerId ) {
    uint16_t bestFree = RESOURCE_IDX_INVALID;
    int64_t bestFreeDistSq = fx_sq_i64( fx_from_int( 220 ) );
    uint16_t bestAny = RESOURCE_IDX_INVALID;
    int64_t bestAnyDistSq = fx_sq_i64( fx_from_int( 220 ) );

    for ( uint16_t i = 0; i < sim.resourceCount; ++i ) {
        const ResourceNode & r = sim.resources[i];
        if ( !r.active || r.kind != Resource_Mineral || r.amount <= 0 ) {
            continue;
        }
        int64_t dsq = fxv_dist_sq_i64( nearPos, r.pos );
        if ( dsq < bestAnyDistSq ) {
            bestAnyDistSq = dsq;
            bestAny = i;
        }
        bool isFree = !r.harvesterId.valid() || r.harvesterId == workerId || sim_get_entity( sim, r.harvesterId ) == nullptr;
        if ( isFree && ( dsq < bestFreeDistSq || i == preferIdx ) ) {
            if ( i == preferIdx && dsq < fx_sq_i64( fx_from_int( 220 ) ) ) {
                return preferIdx;
            }
            bestFreeDistSq = dsq;
            bestFree = i;
        }
    }
    return bestFree != RESOURCE_IDX_INVALID ? bestFree : bestAny;
}

/*
==========================
Distance from point to entity surface (handles building rectangles & unit circles)
==========================
*/
static Fixed sim_dist_to_entity_edge( FixVec2 pos, const Entity & target ) {
    const EntityDef & def = entity_def( target.kind );
    if ( def.isBuilding ) {
        Fixed halfW = fx_from_int( (int32_t) def.tileW * BUILD_TILE_PX / 2 );
        Fixed halfH = fx_from_int( (int32_t) def.tileH * BUILD_TILE_PX / 2 );
        Fixed clampedX = fx_clamp( pos.x, target.pos.x - halfW, target.pos.x + halfW );
        Fixed clampedY = fx_clamp( pos.y, target.pos.y - halfH, target.pos.y + halfH );
        return fxv_dist( pos, fxv( clampedX, clampedY ) );
    }
    Fixed d = fxv_dist( pos, target.pos ) - fx_from_int( def.radiusPx );
    return d.raw > 0 ? d : FX_ZERO;
}

static Fixed sim_dist_to_resource_edge( FixVec2 pos, const ResourceNode & r ) {
    Fixed halfW = fx_from_int( (int32_t) r.tileW * BUILD_TILE_PX / 2 );
    Fixed halfH = fx_from_int( (int32_t) r.tileH * BUILD_TILE_PX / 2 );
    Fixed clampedX = fx_clamp( pos.x, r.pos.x - halfW, r.pos.x + halfW );
    Fixed clampedY = fx_clamp( pos.y, r.pos.y - halfH, r.pos.y + halfH );
    return fxv_dist( pos, fxv( clampedX, clampedY ) );
}

/*
==========================
Apply a single deterministic SimCommand
==========================
*/
static void sim_apply_command( SimState & sim, Arena & scratch, const SimCommand & cmd ) {
    if ( cmd.playerId >= sim.playerCount || sim.players[cmd.playerId].defeated ) {
        return;
    }

    bool queueOrder = ( cmd.flags & CMD_FLAG_QUEUE ) != 0;

    // Multi-Building Select training: pick eligible building with shortest queue
    if ( cmd.type == Cmd_Train ) {
        EntityKind unitKind = (EntityKind) cmd.param;
        if ( !entity_kind_is_unit( unitKind ) ) {
            return;
        }
        const EntityDef & uDef = entity_def( unitKind );
        PlayerState & ps = sim.players[cmd.playerId];
        if ( ps.minerals < uDef.mineralCost || ps.gas < uDef.gasCost ) {
            return;
        }
        if ( ps.supplyUsed + uDef.supplyCost > ps.supplyCap ) {
            return;
        }

        Entity * bestBldg = nullptr;
        uint8_t bestQueue = MAX_TRAIN_QUEUE;
        for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
            Entity * b = sim_get_entity( sim, cmd.entities[i] );
            if ( !b || b->owner != cmd.playerId || b->underConstruction ) {
                continue;
            }
            if ( b->kind != uDef.trainedAt || b->trainCount >= MAX_TRAIN_QUEUE ) {
                continue;
            }
            if ( b->trainCount < bestQueue ) {
                bestQueue = b->trainCount;
                bestBldg = b;
            }
        }

        if ( bestBldg ) {
            ps.minerals -= uDef.mineralCost;
            ps.gas -= uDef.gasCost;
            bestBldg->trainQueue[bestBldg->trainCount++] = unitKind;
            sim_recalc_supply( sim );
        }
        return;
    }

    if ( cmd.type == Cmd_CancelTrain ) {
        for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
            Entity * b = sim_get_entity( sim, cmd.entities[i] );
            if ( !b || b->owner != cmd.playerId || b->trainCount == 0 ) {
                continue;
            }
            uint8_t slot = cmd.param < b->trainCount ? cmd.param : ( b->trainCount - 1 );
            EntityKind cancelled = b->trainQueue[slot];
            const EntityDef & uDef = entity_def( cancelled );
            sim.players[cmd.playerId].minerals += uDef.mineralCost;
            sim.players[cmd.playerId].gas += uDef.gasCost;
            for ( uint8_t q = slot + 1; q < b->trainCount; ++q ) {
                b->trainQueue[q - 1] = b->trainQueue[q];
            }
            b->trainCount--;
            if ( slot == 0 ) {
                b->trainProgressTicks = 0;
            }
            sim_recalc_supply( sim );
            break; // cancel one per click
        }
        return;
    }

    if ( cmd.type == Cmd_SetRally ) {
        for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
            Entity * b = sim_get_entity( sim, cmd.entities[i] );
            if ( !b || b->owner != cmd.playerId || !entity_def( b->kind ).isBuilding ) {
                continue;
            }
            b->rallyPos = fxv( fx_raw( cmd.targetX ), fx_raw( cmd.targetY ) );
            b->rallyResourceIdx = cmd.targetResourceIdx;
            b->rallyEntity = cmd.targetEntity;
        }
        return;
    }

    if ( cmd.type == Cmd_Build ) {
        EntityKind bKind = (EntityKind) cmd.param;
        int32_t bx = cmd.targetX;
        int32_t by = cmd.targetY;
        uint16_t geyserIdx = RESOURCE_IDX_INVALID;
        if ( !sim_can_place_building( sim, cmd.playerId, bKind, bx, by, &geyserIdx ) ) {
            return;
        }
        if ( entity_def( bKind ).requiresGeyser && geyserIdx != RESOURCE_IDX_INVALID ) {
            bx = sim.resources[geyserIdx].buildX;
            by = sim.resources[geyserIdx].buildY;
        }
        const EntityDef & bDef = entity_def( bKind );
        FixVec2 buildCenter = map_build_to_world_center( bx, by, bDef.tileW, bDef.tileH );

        // Pick closest selected Worker to execute the build
        Entity * bestWorker = nullptr;
        int64_t bestDistSq = 0x7FFFFFFFFFFFFFFFLL;
        for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
            Entity * u = sim_get_entity( sim, cmd.entities[i] );
            if ( !u || u->owner != cmd.playerId || u->kind != Entity_Worker ) {
                continue;
            }
            int64_t dsq = fxv_dist_sq_i64( u->pos, buildCenter );
            if ( dsq < bestDistSq ) {
                bestDistSq = dsq;
                bestWorker = u;
            }
        }
        if ( bestWorker ) {
            UnitOrder ord = {};
            ord.type = Order_BuildMove;
            ord.targetPos = buildCenter;
            ord.buildKind = bKind;
            ord.buildTileX = bx;
            ord.buildTileY = by;
            ord.targetResourceIdx = geyserIdx;
            entity_push_order( *bestWorker, ord, queueOrder );
        }
        return;
    }

    // Group move / combat / harvest orders for units
    uint32_t groupId = sim.nextGroupMoveId++;
    int32_t validUnitCount = 0;
    for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
        Entity * u = sim_get_entity( sim, cmd.entities[i] );
        if ( u && u->owner == cmd.playerId && entity_kind_is_unit( u->kind ) ) {
            validUnitCount++;
        }
    }

    bool useFlowField = ( validUnitCount >= 4 ) && ( cmd.type == Cmd_Move || cmd.type == Cmd_AttackMove );
    int8_t smallFlowSlot = -1;
    int8_t largeFlowSlot = -1;
    int32_t goalWx = 0, goalWy = 0;
    FixVec2 targetPos = fxv( fx_raw( cmd.targetX ), fx_raw( cmd.targetY ) );

    if ( useFlowField ) {
        map_world_to_walk( targetPos, goalWx, goalWy );
    }

    for ( uint16_t i = 0; i < cmd.entityCount && i < MAX_CMD_ENTITIES; ++i ) {
        Entity * u = sim_get_entity( sim, cmd.entities[i] );
        if ( !u || u->owner != cmd.playerId || !entity_kind_is_unit( u->kind ) ) {
            continue;
        }

        UnitOrder ord = {};
        ord.targetPos = targetPos;
        ord.targetEntity = cmd.targetEntity;
        ord.targetResourceIdx = cmd.targetResourceIdx;
        ord.groupMoveId = groupId;

        switch ( cmd.type ) {
            case Cmd_Move:
                ord.type = Order_Move;
                entity_push_order( *u, ord, queueOrder );
                break;
            case Cmd_AttackMove:
                ord.type = Order_AttackMove;
                entity_push_order( *u, ord, queueOrder );
                break;
            case Cmd_AttackTarget:
                ord.type = Order_AttackTarget;
                entity_push_order( *u, ord, queueOrder );
                break;
            case Cmd_Patrol:
                ord.type = Order_Patrol;
                ord.patrolOrigin = u->pos;
                entity_push_order( *u, ord, queueOrder );
                break;
            case Cmd_HoldPosition:
                ord.type = Order_HoldPosition;
                entity_push_order( *u, ord, false );
                break;
            case Cmd_Stop:
                entity_clear_orders( *u );
                break;
            case Cmd_Harvest:
                if ( u->kind == Entity_Worker ) {
                    // Check if target is an unfinished friendly building -> resume building!
                    Entity * te = sim_get_entity( sim, cmd.targetEntity );
                    if ( te && te->owner == cmd.playerId && entity_def( te->kind ).isBuilding && te->underConstruction ) {
                        ord.type = Order_BuildConstruct;
                        ord.targetPos = te->pos;
                        entity_push_order( *u, ord, queueOrder );
                    } else if ( te && te->owner == cmd.playerId && te->kind == Entity_Refinery && !te->underConstruction ) {
                        ord.type = Order_HarvestMove;
                        ord.targetPos = te->pos;
                        ord.targetEntity = cmd.targetEntity;
                        ord.targetResourceIdx = te->geyserResourceIdx;
                        u->lastRefineryId = cmd.targetEntity;
                        u->lastResourceIdx = te->geyserResourceIdx;
                        entity_push_order( *u, ord, queueOrder );
                    } else if ( cmd.targetResourceIdx < sim.resourceCount && sim.resources[cmd.targetResourceIdx].active ) {
                        const ResourceNode & res = sim.resources[cmd.targetResourceIdx];
                        if ( res.kind == Resource_Geyser && res.refineryId.valid() ) {
                            Entity * ref = sim_get_entity( sim, res.refineryId );
                            if ( ref && ref->owner == cmd.playerId && !ref->underConstruction ) {
                                ord.type = Order_HarvestMove;
                                ord.targetPos = ref->pos;
                                ord.targetEntity = res.refineryId;
                                ord.targetResourceIdx = cmd.targetResourceIdx;
                                u->lastRefineryId = res.refineryId;
                                u->lastResourceIdx = cmd.targetResourceIdx;
                                entity_push_order( *u, ord, queueOrder );
                            }
                        } else if ( res.kind == Resource_Mineral ) {
                            ord.type = Order_HarvestMove;
                            ord.targetPos = res.pos;
                            ord.targetEntity = ENTITY_ID_INVALID;
                            ord.targetResourceIdx = cmd.targetResourceIdx;
                            u->lastRefineryId = ENTITY_ID_INVALID;
                            u->lastResourceIdx = cmd.targetResourceIdx;
                            entity_push_order( *u, ord, queueOrder );
                        }
                    }
                }
                break;
            default:
                break;
        }

        // Pre-bind shared flow field when executing immediate group move/attack-move
        if ( useFlowField && !queueOrder && u->orderCount == 1 ) {
            uint8_t cl = entity_def( u->kind ).clearanceNeeded;
            if ( cl >= 2 ) {
                if ( largeFlowSlot < 0 ) {
                    largeFlowSlot = flow_cache_get_or_build( sim.pathCache, sim.map, scratch, goalWx, goalWy, 2, sim.tick );
                }
                u->flowSlot = largeFlowSlot;
                u->flowObstacleVer = sim.map.obstacleVersion;
            } else {
                if ( smallFlowSlot < 0 ) {
                    smallFlowSlot = flow_cache_get_or_build( sim.pathCache, sim.map, scratch, goalWx, goalWy, 1, sim.tick );
                }
                u->flowSlot = smallFlowSlot;
                u->flowObstacleVer = sim.map.obstacleVersion;
            }
        }
    }
}

/*
==========================
Find nearest enemy entity within range using spatial hash grid
==========================
*/
static EntityId sim_find_nearest_enemy( const SimState & sim, const SpatialGrid & grid, const Entity & self, int32_t rangePx ) {
    Fixed range = fx_from_int( rangePx );
    int32_t minCx, minCy, maxCx, maxCy;
    spatial_grid_bounds( self.pos, range + fx_from_int( 64 ), minCx, minCy, maxCx, maxCy );

    EntityId bestId = ENTITY_ID_INVALID;
    Fixed bestDist = range + fx_from_int( 1 );
    bool bestIsUnit = false;

    for ( int32_t cy = minCy; cy <= maxCy; ++cy ) {
        for ( int32_t cx = minCx; cx <= maxCx; ++cx ) {
            int16_t idx = grid.cellHead[cy * SPATIAL_GRID_W + cx];
            while ( idx >= 0 ) {
                const Entity & other = sim.entities[idx];
                if ( other.alive && other.owner != self.owner ) {
                    Fixed d = sim_dist_to_entity_edge( self.pos, other );
                    if ( d <= range ) {
                        bool isUnit = entity_kind_is_unit( other.kind );
                        // Prioritize threatening units over buildings unless building is much closer
                        bool prefer = false;
                        if ( !bestId.valid() ) {
                            prefer = true;
                        } else if ( isUnit && !bestIsUnit ) {
                            prefer = true;
                        } else if ( isUnit == bestIsUnit && d < bestDist ) {
                            prefer = true;
                        }
                        if ( prefer ) {
                            bestDist = d;
                            bestId = { (uint16_t) idx, other.gen };
                            bestIsUnit = isUnit;
                        }
                    }
                }
                idx = grid.nextIdx[idx];
            }
        }
    }
    return bestId;
}

/*
==========================
Fire weapon from attacker at target
==========================
*/
static void sim_fire_weapon( SimState & sim, Entity & attacker, Entity & target, EntityId targetId ) {
    const EntityDef & def = entity_def( attacker.kind );
    attacker.attackCooldown = def.attackCooldownTicks;
    attacker.muzzleFlashTicks = 3;
    attacker.facing = fxv_facing8( target.pos - attacker.pos );

    if ( def.projectileSpeedPx <= 0 ) {
        // Instant melee hit
        int32_t armor = entity_def( target.kind ).armor;
        int32_t dmg = def.attackDamage - armor;
        if ( dmg < 1 ) {
            dmg = 1;
        }
        target.hp -= dmg;
        sim_emit_event( sim, SimEvent_HitSpark, attacker.owner, target.pos );
        return;
    }

    for ( int32_t i = 0; i < MAX_PROJECTILES; ++i ) {
        if ( !sim.projectiles[i].active ) {
            Projectile & pr = sim.projectiles[i];
            pr.active = true;
            pr.owner = attacker.owner;
            pr.sourceKind = attacker.kind;
            pr.pos = attacker.pos;
            pr.prevPos = attacker.pos;
            pr.targetPos = target.pos;
            pr.targetEntity = targetId;
            pr.damage = def.attackDamage;
            pr.speedPxPerSec = def.projectileSpeedPx;
            break;
        }
    }
}

/*
==========================
Compute desired movement direction for a unit toward targetPos using FlowField or A*
==========================
*/
static FixVec2 sim_compute_nav_dir( SimState & sim, Arena & scratch, Entity & u, FixVec2 targetPos ) {
    const EntityDef & def = entity_def( u.kind );
    uint8_t cl = def.clearanceNeeded;

    int32_t ux = 0, uy = 0, gx = 0, gy = 0;
    map_world_to_walk( u.pos, ux, uy );
    map_world_to_walk( targetPos, gx, gy );

    // Direct line of sight when close or straight shot
    if ( map_has_line_of_sight( sim.map, ux, uy, gx, gy, cl ) ) {
        return fxv_normalize( targetPos - u.pos );
    }

    // Flow field pathing (preferred for groups)
    if ( u.flowSlot >= 0 ) {
        if ( !flow_field_is_valid( sim.pathCache, u.flowSlot, sim.map.obstacleVersion ) ) {
            u.flowSlot = flow_cache_get_or_build( sim.pathCache, sim.map, scratch, gx, gy, cl, sim.tick );
            u.flowObstacleVer = sim.map.obstacleVersion;
        }
        if ( u.flowSlot >= 0 ) {
            const FlowFieldSlot & slot = sim.pathCache.slots[u.flowSlot];
            // If we reached the goal walk tile, steer directly to exact click position
            if ( ux == slot.goalWx && uy == slot.goalWy ) {
                return fxv_normalize( targetPos - u.pos );
            }
            FixVec2 dir = flow_field_sample( sim.pathCache, u.flowSlot, u.pos );
            if ( dir != FXV_ZERO ) {
                return dir;
            }
        }
    }

    // Single-unit Octile A* + LOS string-pulling
    bool needPath = ( u.path.count == 0 || u.path.current >= u.path.count );
    if ( !needPath && u.repathCooldown == 0 && u.flowObstacleVer != sim.map.obstacleVersion ) {
        needPath = true;
    }

    if ( needPath && u.repathCooldown == 0 ) {
        path_find_astar( sim.map, scratch, u.pos, targetPos, cl, u.path );
        u.flowObstacleVer = sim.map.obstacleVersion;
        u.repathCooldown = 10;
    }

    while ( u.path.current < u.path.count ) {
        FixVec2 wp = u.path.waypoints[u.path.current];
        if ( fxv_dist_sq_i64( u.pos, wp ) <= fx_sq_i64( fx_from_int( 14 ) ) ) {
            u.path.current++;
        } else {
            return fxv_normalize( wp - u.pos );
        }
    }

    return fxv_normalize( targetPos - u.pos );
}

/*
==========================
Find nearest walkable spawn point around a building biased toward its rally point
==========================
*/
static FixVec2 sim_find_spawn_pos( const SimState & sim, const Entity & bldg, uint8_t clearanceNeeded ) {
    const EntityDef & bDef = entity_def( bldg.kind );
    int32_t minWx = bldg.buildX * WALK_PER_BUILD - 1;
    int32_t minWy = bldg.buildY * WALK_PER_BUILD - 1;
    int32_t maxWx = ( bldg.buildX + (int32_t) bDef.tileW ) * WALK_PER_BUILD;
    int32_t maxWy = ( bldg.buildY + (int32_t) bDef.tileH ) * WALK_PER_BUILD;

    FixVec2 bestPos = bldg.pos;
    int64_t bestDistSq = 0x7FFFFFFFFFFFFFFFLL;
    bool found = false;

    for ( int32_t ring = 0; ring < 3 && !found; ++ring ) {
        int32_t x0 = minWx - ring;
        int32_t y0 = minWy - ring;
        int32_t x1 = maxWx + ring;
        int32_t y1 = maxWy + ring;

        for ( int32_t wy = y0; wy <= y1; ++wy ) {
            for ( int32_t wx = x0; wx <= x1; ++wx ) {
                if ( wx != x0 && wx != x1 && wy != y0 && wy != y1 ) {
                    continue;
                }
                if ( map_is_walkable( sim.map, wx, wy, clearanceNeeded ) ) {
                    FixVec2 p = map_walk_to_world_center( wx, wy );
                    int64_t dsq = fxv_dist_sq_i64( p, bldg.rallyPos );
                    if ( dsq < bestDistSq ) {
                        bestDistSq = dsq;
                        bestPos = p;
                        found = true;
                    }
                }
            }
        }
    }
    return bestPos;
}

/*
==========================
Update buildings (production queues)
==========================
*/
static void sim_update_buildings( SimState & sim ) {
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        Entity & b = sim.entities[i];
        if ( !b.alive || !entity_def( b.kind ).isBuilding || b.underConstruction ) {
            continue;
        }
        if ( b.trainCount == 0 ) {
            continue;
        }

        EntityKind prodKind = b.trainQueue[0];
        const EntityDef & uDef = entity_def( prodKind );
        b.trainProgressTicks++;

        if ( b.trainProgressTicks >= uDef.buildTicks ) {
            b.trainProgressTicks = 0;
            for ( uint8_t q = 1; q < b.trainCount; ++q ) {
                b.trainQueue[q - 1] = b.trainQueue[q];
            }
            b.trainCount--;

            FixVec2 spawnPos = sim_find_spawn_pos( sim, b, uDef.clearanceNeeded );
            EntityId uid = sim_spawn_unit( sim, prodKind, b.owner, spawnPos );
            Entity * u = sim_get_entity( sim, uid );
            if ( u ) {
                sim_emit_event( sim, SimEvent_UnitTrained, b.owner, spawnPos );
                // Issue rally order
                UnitOrder ord = {};
                if ( u->kind == Entity_Worker && b.rallyResourceIdx < sim.resourceCount && sim.resources[b.rallyResourceIdx].active ) {
                    const ResourceNode & res = sim.resources[b.rallyResourceIdx];
                    if ( res.kind == Resource_Mineral ) {
                        ord.type = Order_HarvestMove;
                        ord.targetPos = res.pos;
                        ord.targetResourceIdx = b.rallyResourceIdx;
                        u->lastResourceIdx = b.rallyResourceIdx;
                        entity_push_order( *u, ord, false );
                    } else if ( res.kind == Resource_Geyser && res.refineryId.valid() ) {
                        Entity * ref = sim_get_entity( sim, res.refineryId );
                        if ( ref && ref->owner == b.owner && !ref->underConstruction ) {
                            ord.type = Order_HarvestMove;
                            ord.targetPos = ref->pos;
                            ord.targetEntity = res.refineryId;
                            ord.targetResourceIdx = b.rallyResourceIdx;
                            u->lastRefineryId = res.refineryId;
                            u->lastResourceIdx = b.rallyResourceIdx;
                            entity_push_order( *u, ord, false );
                        }
                    }
                } else if ( u->kind == Entity_Worker && b.rallyEntity.valid() ) {
                    Entity * ref = sim_get_entity( sim, b.rallyEntity );
                    if ( ref && ref->owner == b.owner && ref->kind == Entity_Refinery && !ref->underConstruction ) {
                        ord.type = Order_HarvestMove;
                        ord.targetPos = ref->pos;
                        ord.targetEntity = b.rallyEntity;
                        ord.targetResourceIdx = ref->geyserResourceIdx;
                        u->lastRefineryId = b.rallyEntity;
                        u->lastResourceIdx = ref->geyserResourceIdx;
                        entity_push_order( *u, ord, false );
                    }
                } else {
                    ord.type = Order_Move;
                    ord.targetPos = b.rallyPos;
                    ord.groupMoveId = sim.nextGroupMoveId++;
                    entity_push_order( *u, ord, false );
                }
            }
            sim_recalc_supply( sim );
        }
    }
}

/*
==========================
Resolve unit circle vs static/dynamic blocked walk tiles with clean axis sliding
==========================
*/
static void sim_resolve_map_collision( const SimMap & map, Entity & u ) {
    Fixed r = fx_from_int( entity_def( u.kind ).radiusPx );
    int32_t minWx = ( fx_to_int( u.pos.x - r ) ) / WALK_TILE_PX - 1;
    int32_t maxWx = ( fx_to_int( u.pos.x + r ) ) / WALK_TILE_PX + 1;
    int32_t minWy = ( fx_to_int( u.pos.y - r ) ) / WALK_TILE_PX - 1;
    int32_t maxWy = ( fx_to_int( u.pos.y + r ) ) / WALK_TILE_PX + 1;

    for ( int32_t wy = minWy; wy <= maxWy; ++wy ) {
        for ( int32_t wx = minWx; wx <= maxWx; ++wx ) {
            if ( !map_is_walk_blocked( map, wx, wy ) ) {
                continue;
            }
            Fixed boxMinX = fx_from_int( wx * WALK_TILE_PX );
            Fixed boxMinY = fx_from_int( wy * WALK_TILE_PX );
            Fixed boxMaxX = fx_from_int( ( wx + 1 ) * WALK_TILE_PX );
            Fixed boxMaxY = fx_from_int( ( wy + 1 ) * WALK_TILE_PX );

            Fixed closestX = fx_clamp( u.pos.x, boxMinX, boxMaxX );
            Fixed closestY = fx_clamp( u.pos.y, boxMinY, boxMaxY );
            FixVec2 diff = u.pos - fxv( closestX, closestY );
            int64_t distSq = fxv_len_sq_i64( diff );
            int64_t rSq = fx_sq_i64( r );

            if ( distSq < rSq ) {
                if ( distSq == 0 ) {
                    // Center inside blocked tile: push out along shortest axis
                    Fixed dl = u.pos.x - boxMinX;
                    Fixed dr = boxMaxX - u.pos.x;
                    Fixed dt = u.pos.y - boxMinY;
                    Fixed db = boxMaxY - u.pos.y;
                    Fixed m = fx_min( fx_min( dl, dr ), fx_min( dt, db ) );
                    if ( m == dl ) {
                        u.pos.x = boxMinX - r;
                    } else if ( m == dr ) {
                        u.pos.x = boxMaxX + r;
                    } else if ( m == dt ) {
                        u.pos.y = boxMinY - r;
                    } else {
                        u.pos.y = boxMaxY + r;
                    }
                } else {
                    Fixed dist = { (int32_t) isqrt64( (uint64_t) distSq ) };
                    Fixed pen = r - dist;
                    FixVec2 n = { fx_div( diff.x, dist ), fx_div( diff.y, dist ) };
                    u.pos += fxv_scale( n, pen );
                }
            }
        }
    }

    // World border clamp
    Fixed margin = fx_from_int( BUILD_TILE_PX ) + r;
    u.pos.x = fx_clamp( u.pos.x, margin, fx_from_int( MAP_WORLD_W ) - margin );
    u.pos.y = fx_clamp( u.pos.y, margin, fx_from_int( MAP_WORLD_H ) - margin );
}

/*
==========================
Update units: AI state machines, harvesting, building, combat, steering & collision
==========================
*/
static void sim_update_units( SimState & sim, Arena & scratch, const SpatialGrid & grid ) {
    // First pass: unit AI & desired movement velocity
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        Entity & u = sim.entities[i];
        if ( !u.alive || entity_def( u.kind ).isBuilding ) {
            continue;
        }

        const EntityDef & def = entity_def( u.kind );
        EntityId selfId = { (uint16_t) i, u.gen };
        Fixed speedPerTick = fx_div( fx_from_int( def.speedPxPerSec ), fx_from_int( SIM_TICK_RATE ) );

        if ( u.attackCooldown > 0 ) {
            u.attackCooldown--;
        }
        if ( u.muzzleFlashTicks > 0 ) {
            u.muzzleFlashTicks--;
        }
        if ( u.repathCooldown > 0 ) {
            u.repathCooldown--;
        }
        if ( u.arrivedHoldTicks > 0 ) {
            u.arrivedHoldTicks--;
        }

        u.vel = FXV_ZERO;

        // Idle behavior: auto-acquire enemies in acquisition range (workers only retaliate if very close)
        if ( u.orderCount == 0 ) {
            int32_t acqRange = ( u.kind == Entity_Worker ) ? 48 : def.acquireRangePx;
            EntityId enemyId = sim_find_nearest_enemy( sim, grid, u, acqRange );
            if ( enemyId.valid() ) {
                Entity * enemy = sim_get_entity( sim, enemyId );
                Fixed dist = sim_dist_to_entity_edge( u.pos, *enemy );
                if ( dist <= fx_from_int( def.attackRangePx ) ) {
                    if ( u.attackCooldown == 0 ) {
                        sim_fire_weapon( sim, u, *enemy, enemyId );
                    }
                } else if ( u.kind != Entity_Worker ) {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, enemy->pos );
                    u.vel = fxv_scale( dir, speedPerTick );
                }
            }
            continue;
        }

        UnitOrder & ord = u.orders[0];

        switch ( ord.type ) {
            case Order_Move: {
                Fixed dist = fxv_dist( u.pos, ord.targetPos );
                if ( dist <= fx_from_int( 10 ) ) {
                    u.arrivedGroupId = ord.groupMoveId;
                    u.arrivedHoldTicks = 40;
                    entity_pop_order( u );
                } else {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, ord.targetPos );
                    Fixed step = fx_min( speedPerTick, dist );
                    u.vel = fxv_scale( dir, step );
                }
                break;
            }

            case Order_AttackMove: {
                EntityId enemyId = sim_find_nearest_enemy( sim, grid, u, def.acquireRangePx );
                if ( enemyId.valid() ) {
                    Entity * enemy = sim_get_entity( sim, enemyId );
                    Fixed dist = sim_dist_to_entity_edge( u.pos, *enemy );
                    if ( dist <= fx_from_int( def.attackRangePx ) ) {
                        if ( u.attackCooldown == 0 ) {
                            sim_fire_weapon( sim, u, *enemy, enemyId );
                        }
                    } else {
                        FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, enemy->pos );
                        u.vel = fxv_scale( dir, speedPerTick );
                    }
                } else {
                    Fixed dist = fxv_dist( u.pos, ord.targetPos );
                    if ( dist <= fx_from_int( 12 ) ) {
                        u.arrivedGroupId = ord.groupMoveId;
                        u.arrivedHoldTicks = 40;
                        entity_pop_order( u );
                    } else {
                        FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, ord.targetPos );
                        u.vel = fxv_scale( dir, fx_min( speedPerTick, dist ) );
                    }
                }
                break;
            }

            case Order_AttackTarget: {
                Entity * target = sim_get_entity( sim, ord.targetEntity );
                if ( !target || target->owner == u.owner ) {
                    entity_pop_order( u );
                    break;
                }
                Fixed dist = sim_dist_to_entity_edge( u.pos, *target );
                if ( dist <= fx_from_int( def.attackRangePx ) ) {
                    if ( u.attackCooldown == 0 ) {
                        sim_fire_weapon( sim, u, *target, ord.targetEntity );
                    }
                } else {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, target->pos );
                    u.vel = fxv_scale( dir, speedPerTick );
                }
                break;
            }

            case Order_Patrol: {
                EntityId enemyId = sim_find_nearest_enemy( sim, grid, u, def.acquireRangePx );
                if ( enemyId.valid() ) {
                    Entity * enemy = sim_get_entity( sim, enemyId );
                    Fixed dist = sim_dist_to_entity_edge( u.pos, *enemy );
                    if ( dist <= fx_from_int( def.attackRangePx ) ) {
                        if ( u.attackCooldown == 0 ) {
                            sim_fire_weapon( sim, u, *enemy, enemyId );
                        }
                    } else {
                        FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, enemy->pos );
                        u.vel = fxv_scale( dir, speedPerTick );
                    }
                } else {
                    FixVec2 dest = ord.patrolReturning ? ord.patrolOrigin : ord.targetPos;
                    Fixed dist = fxv_dist( u.pos, dest );
                    if ( dist <= fx_from_int( 12 ) ) {
                        ord.patrolReturning = !ord.patrolReturning;
                        u.path.count = 0;
                        u.flowSlot = -1;
                    } else {
                        FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, dest );
                        u.vel = fxv_scale( dir, fx_min( speedPerTick, dist ) );
                    }
                }
                break;
            }

            case Order_HoldPosition: {
                EntityId enemyId = sim_find_nearest_enemy( sim, grid, u, def.attackRangePx );
                if ( enemyId.valid() ) {
                    Entity * enemy = sim_get_entity( sim, enemyId );
                    if ( u.attackCooldown == 0 ) {
                        sim_fire_weapon( sim, u, *enemy, enemyId );
                    }
                }
                break;
            }

            case Order_HarvestMove: {
                // Already carrying cargo? Return it first
                if ( u.cargoAmount > 0 ) {
                    EntityId ccId = sim_find_nearest_dropoff( sim, u.owner, u.pos );
                    if ( ccId.valid() ) {
                        ord.type = Order_HarvestReturn;
                        ord.targetEntity = ccId;
                        ord.targetPos = sim_get_entity( sim, ccId )->pos;
                        u.path.count = 0;
                        break;
                    }
                }

                // Gas refinery harvest
                if ( ord.targetEntity.valid() ) {
                    Entity * ref = sim_get_entity( sim, ord.targetEntity );
                    if ( !ref || ref->kind != Entity_Refinery || ref->underConstruction || ref->geyserResourceIdx >= sim.resourceCount ) {
                        entity_pop_order( u );
                        break;
                    }
                    ResourceNode & geyser = sim.resources[ref->geyserResourceIdx];
                    if ( !geyser.active || geyser.amount <= 0 ) {
                        entity_pop_order( u );
                        break;
                    }
                    Fixed dist = sim_dist_to_entity_edge( u.pos, *ref );
                    if ( dist <= fx_from_int( def.radiusPx + 10 ) ) {
                        ord.type = Order_HarvestMine;
                        u.harvestTimer = HARVEST_MINE_TICKS;
                        u.facing = fxv_facing8( ref->pos - u.pos );
                    } else {
                        FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, ref->pos );
                        u.vel = fxv_scale( dir, speedPerTick );
                    }
                    break;
                }

                // Mineral patch harvest
                if ( ord.targetResourceIdx >= sim.resourceCount || !sim.resources[ord.targetResourceIdx].active ) {
                    uint16_t alt = sim_find_nearby_mineral( sim, ord.targetPos, RESOURCE_IDX_INVALID, selfId );
                    if ( alt == RESOURCE_IDX_INVALID ) {
                        entity_pop_order( u );
                        break;
                    }
                    ord.targetResourceIdx = alt;
                    ord.targetPos = sim.resources[alt].pos;
                    u.lastResourceIdx = alt;
                }

                ResourceNode & res = sim.resources[ord.targetResourceIdx];
                Fixed dist = sim_dist_to_resource_edge( u.pos, res );
                if ( dist <= fx_from_int( def.radiusPx + 10 ) ) {
                    // If occupied by another worker, try switching to an adjacent open mineral patch
                    if ( res.harvesterId.valid() && res.harvesterId != selfId && sim_get_entity( sim, res.harvesterId ) != nullptr ) {
                        uint16_t alt = sim_find_nearby_mineral( sim, res.pos, RESOURCE_IDX_INVALID, selfId );
                        if ( alt != RESOURCE_IDX_INVALID && alt != ord.targetResourceIdx ) {
                            ResourceNode & altRes = sim.resources[alt];
                            if ( !altRes.harvesterId.valid() || sim_get_entity( sim, altRes.harvesterId ) == nullptr ) {
                                ord.targetResourceIdx = alt;
                                ord.targetPos = altRes.pos;
                                u.lastResourceIdx = alt;
                                break;
                            }
                        }
                        // Wait in place until slot frees
                        break;
                    }
                    res.harvesterId = selfId;
                    ord.type = Order_HarvestMine;
                    u.harvestTimer = HARVEST_MINE_TICKS;
                    u.facing = fxv_facing8( res.pos - u.pos );
                } else {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, res.pos );
                    u.vel = fxv_scale( dir, speedPerTick );
                }
                break;
            }

            case Order_HarvestMine: {
                if ( u.harvestTimer > 0 ) {
                    u.harvestTimer--;
                    break;
                }
                if ( ord.targetEntity.valid() ) {
                    Entity * ref = sim_get_entity( sim, ord.targetEntity );
                    if ( !ref || ref->geyserResourceIdx >= sim.resourceCount ) {
                        entity_pop_order( u );
                        break;
                    }
                    ResourceNode & geyser = sim.resources[ref->geyserResourceIdx];
                    int32_t take = geyser.amount < HARVEST_CARGO_AMOUNT ? geyser.amount : HARVEST_CARGO_AMOUNT;
                    geyser.amount -= take;
                    u.cargoKind = 2; // gas
                    u.cargoAmount = (uint8_t) take;
                } else if ( ord.targetResourceIdx < sim.resourceCount ) {
                    ResourceNode & res = sim.resources[ord.targetResourceIdx];
                    if ( res.harvesterId == selfId ) {
                        res.harvesterId = ENTITY_ID_INVALID;
                    }
                    if ( res.active && res.amount > 0 ) {
                        int32_t take = res.amount < HARVEST_CARGO_AMOUNT ? res.amount : HARVEST_CARGO_AMOUNT;
                        res.amount -= take;
                        u.cargoKind = 1; // mineral
                        u.cargoAmount = (uint8_t) take;
                        if ( res.amount <= 0 ) {
                            res.active = false;
                            map_stamp_footprint( sim.map, res.buildX, res.buildY, res.tileW, res.tileH, false );
                        }
                    }
                }

                EntityId ccId = sim_find_nearest_dropoff( sim, u.owner, u.pos );
                if ( ccId.valid() && u.cargoAmount > 0 ) {
                    ord.type = Order_HarvestReturn;
                    ord.targetEntity = ccId;
                    ord.targetPos = sim_get_entity( sim, ccId )->pos;
                    u.path.count = 0;
                } else {
                    entity_pop_order( u );
                }
                break;
            }

            case Order_HarvestReturn: {
                Entity * cc = sim_get_entity( sim, ord.targetEntity );
                if ( !cc ) {
                    EntityId altCc = sim_find_nearest_dropoff( sim, u.owner, u.pos );
                    if ( !altCc.valid() ) {
                        entity_pop_order( u );
                        break;
                    }
                    ord.targetEntity = altCc;
                    cc = sim_get_entity( sim, altCc );
                }

                Fixed dist = sim_dist_to_entity_edge( u.pos, *cc );
                if ( dist <= fx_from_int( def.radiusPx + 10 ) ) {
                    if ( u.cargoKind == 1 ) {
                        sim.players[u.owner].minerals += u.cargoAmount;
                    } else if ( u.cargoKind == 2 ) {
                        sim.players[u.owner].gas += u.cargoAmount;
                    }
                    u.cargoKind = 0;
                    u.cargoAmount = 0;

                    // Loop back to resource
                    if ( u.lastRefineryId.valid() && sim_get_entity( sim, u.lastRefineryId ) != nullptr ) {
                        Entity * ref = sim_get_entity( sim, u.lastRefineryId );
                        ord.type = Order_HarvestMove;
                        ord.targetEntity = u.lastRefineryId;
                        ord.targetResourceIdx = ref->geyserResourceIdx;
                        ord.targetPos = ref->pos;
                        u.path.count = 0;
                    } else {
                        uint16_t rIdx = u.lastResourceIdx;
                        if ( rIdx >= sim.resourceCount || !sim.resources[rIdx].active ) {
                            rIdx = sim_find_nearby_mineral( sim, cc->pos, RESOURCE_IDX_INVALID, selfId );
                        }
                        if ( rIdx != RESOURCE_IDX_INVALID ) {
                            ord.type = Order_HarvestMove;
                            ord.targetEntity = ENTITY_ID_INVALID;
                            ord.targetResourceIdx = rIdx;
                            ord.targetPos = sim.resources[rIdx].pos;
                            u.lastResourceIdx = rIdx;
                            u.path.count = 0;
                        } else {
                            entity_pop_order( u );
                        }
                    }
                } else {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, cc->pos );
                    u.vel = fxv_scale( dir, speedPerTick );
                }
                break;
            }

            case Order_BuildMove: {
                const EntityDef & bDef = entity_def( ord.buildKind );
                FixVec2 center = map_build_to_world_center( ord.buildTileX, ord.buildTileY, bDef.tileW, bDef.tileH );
                Fixed halfW = fx_from_int( (int32_t) bDef.tileW * BUILD_TILE_PX / 2 );
                Fixed halfH = fx_from_int( (int32_t) bDef.tileH * BUILD_TILE_PX / 2 );
                Fixed clampedX = fx_clamp( u.pos.x, center.x - halfW, center.x + halfW );
                Fixed clampedY = fx_clamp( u.pos.y, center.y - halfH, center.y + halfH );
                Fixed edgeDist = fxv_dist( u.pos, fxv( clampedX, clampedY ) );

                if ( edgeDist <= fx_from_int( def.radiusPx + 18 ) ) {
                    PlayerState & ps = sim.players[u.owner];
                    uint16_t gIdx = RESOURCE_IDX_INVALID;
                    if ( ps.minerals >= bDef.mineralCost && ps.gas >= bDef.gasCost &&
                         sim_can_place_building( sim, u.owner, ord.buildKind, ord.buildTileX, ord.buildTileY, &gIdx ) ) {
                        ps.minerals -= bDef.mineralCost;
                        ps.gas -= bDef.gasCost;
                        int32_t bx = ord.buildTileX;
                        int32_t by = ord.buildTileY;
                        if ( bDef.requiresGeyser && gIdx != RESOURCE_IDX_INVALID ) {
                            bx = sim.resources[gIdx].buildX;
                            by = sim.resources[gIdx].buildY;
                        }
                        EntityId bId = sim_spawn_building( sim, ord.buildKind, u.owner, bx, by, true, gIdx );
                        if ( bId.valid() ) {
                            ord.type = Order_BuildConstruct;
                            ord.targetEntity = bId;
                            ord.targetPos = sim_get_entity( sim, bId )->pos;
                            u.path.count = 0;
                        } else {
                            entity_pop_order( u );
                        }
                    } else {
                        entity_pop_order( u );
                    }
                } else {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, center );
                    u.vel = fxv_scale( dir, speedPerTick );
                }
                break;
            }

            case Order_BuildConstruct: {
                Entity * b = sim_get_entity( sim, ord.targetEntity );
                if ( !b || !b->underConstruction ) {
                    entity_pop_order( u );
                    break;
                }
                Fixed edgeDist = sim_dist_to_entity_edge( u.pos, *b );
                if ( edgeDist > fx_from_int( def.radiusPx + 22 ) ) {
                    FixVec2 dir = sim_compute_nav_dir( sim, scratch, u, b->pos );
                    u.vel = fxv_scale( dir, speedPerTick );
                    break;
                }

                u.facing = fxv_facing8( b->pos - u.pos );
                const EntityDef & bDef = entity_def( b->kind );
                b->buildProgressTicks++;
                int32_t hpStep = ( bDef.maxHp * 9 ) / ( bDef.buildTicks * 10 ) + 1;
                b->hp += hpStep;
                if ( b->hp > bDef.maxHp ) {
                    b->hp = bDef.maxHp;
                }

                if ( b->buildProgressTicks >= bDef.buildTicks ) {
                    b->underConstruction = false;
                    b->hp = bDef.maxHp;
                    sim_recalc_supply( sim );
                    sim_emit_event( sim, SimEvent_BuildComplete, b->owner, b->pos );

                    // If we just finished a Refinery, automatically start harvesting gas!
                    if ( b->kind == Entity_Refinery ) {
                        EntityId refId = ord.targetEntity;
                        uint16_t gIdx = b->geyserResourceIdx;
                        FixVec2 refPos = b->pos;
                        entity_pop_order( u );
                        if ( u.orderCount == 0 ) {
                            UnitOrder hOrd = {};
                            hOrd.type = Order_HarvestMove;
                            hOrd.targetEntity = refId;
                            hOrd.targetResourceIdx = gIdx;
                            hOrd.targetPos = refPos;
                            u.lastRefineryId = refId;
                            u.lastResourceIdx = gIdx;
                            entity_push_order( u, hOrd, false );
                        }
                    } else {
                        entity_pop_order( u );
                    }
                }
                break;
            }

            default:
                entity_pop_order( u );
                break;
        }
    }

    // Second pass: smooth local steering (separation + tangential slide + idle friendly yielding + group arrival damping)
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        Entity & u = sim.entities[i];
        if ( !u.alive || entity_def( u.kind ).isBuilding ) {
            continue;
        }

        // Mineral-walking workers bypass unit-unit collision so mineral lines never jam
        bool mineralWalking = false;
        if ( u.kind == Entity_Worker && u.orderCount > 0 ) {
            OrderType ot = u.orders[0].type;
            if ( ot == Order_HarvestMove || ot == Order_HarvestReturn || ot == Order_HarvestMine ) {
                mineralWalking = true;
            }
        }
        if ( mineralWalking ) {
            continue;
        }

        Fixed myR = fx_from_int( entity_def( u.kind ).radiusPx );
        bool iAmMoving = ( u.vel != FXV_ZERO );
        FixVec2 sepPush = FXV_ZERO;
        FixVec2 slidePush = FXV_ZERO;
        bool touchedArrivedGroupmate = false;

        int32_t minCx, minCy, maxCx, maxCy;
        spatial_grid_bounds( u.pos, myR + fx_from_int( 24 ), minCx, minCy, maxCx, maxCy );

        for ( int32_t cy = minCy; cy <= maxCy; ++cy ) {
            for ( int32_t cx = minCx; cx <= maxCx; ++cx ) {
                int16_t j = grid.cellHead[cy * SPATIAL_GRID_W + cx];
                while ( j >= 0 ) {
                    if ( j != i ) {
                        Entity & other = sim.entities[j];
                        if ( other.alive && !entity_def( other.kind ).isBuilding ) {
                            // Ignore mineral-walking workers
                            bool otherMineralWalk = ( other.kind == Entity_Worker && other.orderCount > 0 &&
                                ( other.orders[0].type == Order_HarvestMove || other.orders[0].type == Order_HarvestReturn || other.orders[0].type == Order_HarvestMine ) );
                            if ( !otherMineralWalk ) {
                                Fixed sumR = myR + fx_from_int( entity_def( other.kind ).radiusPx );
                                FixVec2 diff = u.pos - other.pos;
                                int64_t distSq = fxv_len_sq_i64( diff );
                                int64_t sumRSq = fx_sq_i64( sumR + fx_from_int( 2 ) );

                                if ( distSq < sumRSq ) {
                                    Fixed dist = distSq > 0 ? Fixed { (int32_t) isqrt64( (uint64_t) distSq ) } : FX_ZERO;
                                    FixVec2 pushDir;
                                    if ( dist.raw == 0 ) {
                                        // Deterministic tie-break push
                                        pushDir = ( i < j ) ? fxv( FX_UNIT, FX_ZERO ) : fxv( -FX_UNIT, FX_ZERO );
                                    } else {
                                        pushDir = { fx_div( diff.x, dist ), fx_div( diff.y, dist ) };
                                    }

                                    Fixed overlap = ( sumR + fx_from_int( 2 ) ) - dist;
                                    sepPush += fxv_scale( pushDir, fx_mul( overlap, fx_raw( 26214 ) ) ); // 0.4 * overlap

                                    // Tangential slide when moving into another unit
                                    if ( iAmMoving ) {
                                        // Tangent perpendicular to pushDir; pick side aligned with desired velocity
                                        FixVec2 tangA = fxv( -pushDir.y, pushDir.x );
                                        int64_t dotA = (int64_t) u.vel.x.raw * tangA.x.raw + (int64_t) u.vel.y.raw * tangA.y.raw;
                                        FixVec2 tang = ( dotA > 0 || ( dotA == 0 && i < j ) ) ? tangA : -tangA;
                                        slidePush += fxv_scale( tang, fx_from_int( 1 ) );

                                        // Friendly idle yielding: gently nudge idle friendlies out of the lane
                                        if ( other.owner == u.owner && other.orderCount == 0 ) {
                                            other.yieldVel += fxv_scale( -pushDir, fx_from_int( 2 ) );
                                        }
                                    }

                                    // Group arrival propagation
                                    if ( u.orderCount > 0 && ( u.orders[0].type == Order_Move || u.orders[0].type == Order_AttackMove ) ) {
                                        uint32_t gid = u.orders[0].groupMoveId;
                                        if ( gid != 0 && other.arrivedGroupId == gid && other.arrivedHoldTicks > 0 ) {
                                            touchedArrivedGroupmate = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    j = grid.nextIdx[j];
                }
            }
        }

        // Group arrival damping: stop cleanly instead of jittering around arrived groupmates
        if ( touchedArrivedGroupmate && u.orderCount > 0 ) {
            Fixed distGoal = fxv_dist( u.pos, u.orders[0].targetPos );
            if ( distGoal <= fx_from_int( 112 ) ) {
                u.stuckTicks += 4;
                if ( u.stuckTicks >= 12 ) {
                    u.arrivedGroupId = u.orders[0].groupMoveId;
                    u.arrivedHoldTicks = 40;
                    entity_pop_order( u );
                    u.vel = FXV_ZERO;
                }
            }
        } else if ( u.stuckTicks > 0 ) {
            u.stuckTicks--;
        }

        // Apply separation & slide clamped to unit's max step
        Fixed maxStep = fx_div( fx_from_int( entity_def( u.kind ).speedPxPerSec ), fx_from_int( SIM_TICK_RATE ) );
        FixVec2 combined = u.vel + sepPush + slidePush + u.yieldVel;
        u.yieldVel = FXV_ZERO;

        Fixed combLen = fxv_len( combined );
        Fixed limit = iAmMoving ? fx_mul( maxStep, fx_raw( 78643 ) ) : fx_mul( maxStep, fx_raw( 45875 ) ); // 1.2x or 0.7x
        if ( combLen > limit && combLen.raw > 0 ) {
            combined = fxv_scale( fxv_normalize( combined ), limit );
        }
        u.vel = combined;
    }

    // Third pass: integrate position, update facing, resolve wall/building collisions
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        Entity & u = sim.entities[i];
        if ( !u.alive || entity_def( u.kind ).isBuilding ) {
            continue;
        }
        if ( u.vel != FXV_ZERO ) {
            u.pos += u.vel;
            if ( fxv_len_sq_i64( u.vel ) > fx_sq_i64( fx_raw( 16384 ) ) ) { // > 0.25 px/tick
                u.facing = fxv_facing8( u.vel );
            }
            sim_resolve_map_collision( sim.map, u );
        }
    }
}

/*
==========================
Update projectiles & apply damage
==========================
*/
static void sim_update_projectiles( SimState & sim ) {
    for ( int32_t i = 0; i < MAX_PROJECTILES; ++i ) {
        Projectile & pr = sim.projectiles[i];
        if ( !pr.active ) {
            continue;
        }
        pr.prevPos = pr.pos;

        Entity * target = sim_get_entity( sim, pr.targetEntity );
        if ( target ) {
            pr.targetPos = target->pos;
        }

        FixVec2 diff = pr.targetPos - pr.pos;
        Fixed dist = fxv_len( diff );
        Fixed step = fx_div( fx_from_int( pr.speedPxPerSec ), fx_from_int( SIM_TICK_RATE ) );

        if ( dist <= step ) {
            pr.pos = pr.targetPos;
            pr.active = false;
            if ( target ) {
                int32_t armor = entity_def( target->kind ).armor;
                int32_t dmg = pr.damage - armor;
                if ( dmg < 1 ) {
                    dmg = 1;
                }
                target->hp -= dmg;
                SimEventKind ev = ( pr.sourceKind == Entity_Tank ) ? SimEvent_Explosion : SimEvent_HitSpark;
                sim_emit_event( sim, ev, pr.owner, pr.pos );
            }
        } else {
            pr.pos += fxv_scale( fxv_normalize( diff ), step );
        }
    }
}

/*
==========================
Clean up dead entities and check victory conditions
==========================
*/
static void sim_cleanup_deaths( SimState & sim ) {
    bool anyDied = false;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        Entity & e = sim.entities[i];
        if ( !e.alive || e.hp > 0 ) {
            continue;
        }

        anyDied = true;
        const EntityDef & def = entity_def( e.kind );
        sim_emit_event( sim, SimEvent_Explosion, e.owner, e.pos );

        if ( def.isBuilding ) {
            if ( e.geyserResourceIdx < sim.resourceCount ) {
                sim.resources[e.geyserResourceIdx].refineryId = ENTITY_ID_INVALID;
            } else {
                map_stamp_footprint( sim.map, e.buildX, e.buildY, def.tileW, def.tileH, false );
            }
        } else if ( e.kind == Entity_Worker ) {
            // Release any mineral patch lock
            EntityId selfId = { (uint16_t) i, e.gen };
            for ( uint16_t r = 0; r < sim.resourceCount; ++r ) {
                if ( sim.resources[r].harvesterId == selfId ) {
                    sim.resources[r].harvesterId = ENTITY_ID_INVALID;
                }
            }
        }

        e.alive = false;
    }

    if ( anyDied ) {
        sim_recalc_supply( sim );
    }

    // Check victory/defeat: a player is defeated when they have 0 alive buildings
    if ( sim.winnerPlayer == -1 ) {
        int32_t bldgCount[MAX_PLAYERS] = {};
        for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
            const Entity & e = sim.entities[i];
            if ( e.alive && entity_def( e.kind ).isBuilding && e.owner < sim.playerCount ) {
                bldgCount[e.owner]++;
            }
        }

        int32_t alivePlayers = 0;
        int8_t lastAlive = -1;
        for ( uint8_t p = 0; p < sim.playerCount; ++p ) {
            if ( sim.players[p].active && bldgCount[p] == 0 ) {
                sim.players[p].defeated = true;
            }
            if ( sim.players[p].active && !sim.players[p].defeated ) {
                alivePlayers++;
                lastAlive = (int8_t) p;
            }
        }

        if ( alivePlayers == 1 ) {
            sim.winnerPlayer = lastAlive;
        } else if ( alivePlayers == 0 ) {
            sim.winnerPlayer = -2; // draw
        }
    }
}

/*
==========================
Deterministic FNV-1a state checksum across all gameplay state
==========================
*/
static inline void hash_u32( uint32_t & h, uint32_t v ) {
    h ^= v;
    h *= 16777619u;
}

uint32_t sim_compute_hash( const SimState & sim ) {
    uint32_t h = 2166136261u;
    hash_u32( h, sim.tick );
    hash_u32( h, sim.rng.s[0] );
    hash_u32( h, sim.rng.s[1] );
    hash_u32( h, sim.map.obstacleVersion );

    for ( uint8_t p = 0; p < sim.playerCount; ++p ) {
        hash_u32( h, (uint32_t) sim.players[p].minerals );
        hash_u32( h, (uint32_t) sim.players[p].gas );
        hash_u32( h, (uint32_t) sim.players[p].supplyUsed );
        hash_u32( h, (uint32_t) sim.players[p].supplyCap );
    }

    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive ) {
            continue;
        }
        hash_u32( h, (uint32_t) i );
        hash_u32( h, (uint32_t) e.gen );
        hash_u32( h, (uint32_t) e.kind );
        hash_u32( h, (uint32_t) e.owner );
        hash_u32( h, (uint32_t) e.pos.x.raw );
        hash_u32( h, (uint32_t) e.pos.y.raw );
        hash_u32( h, (uint32_t) e.hp );
        hash_u32( h, (uint32_t) e.orderCount );
        if ( e.orderCount > 0 ) {
            hash_u32( h, (uint32_t) e.orders[0].type );
        }
    }

    for ( int32_t i = 0; i < MAX_PROJECTILES; ++i ) {
        const Projectile & pr = sim.projectiles[i];
        if ( !pr.active ) {
            continue;
        }
        hash_u32( h, (uint32_t) pr.pos.x.raw );
        hash_u32( h, (uint32_t) pr.pos.y.raw );
    }

    return h;
}

/*
==========================
Advance deterministic simulation by one 50ms tick
==========================
*/
void sim_step( SimState & sim, Arena & scratch, const SimCommand * cmds, int32_t cmdCount ) {
    arena_reset( scratch );

    // 1. Snapshot prevPos for smooth render interpolation
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( sim.entities[i].alive ) {
            sim.entities[i].prevPos = sim.entities[i].pos;
        }
    }

    // 2. Apply turn commands in strict player order
    if ( cmds && cmdCount > 0 ) {
        for ( uint8_t p = 0; p < sim.playerCount; ++p ) {
            for ( int32_t c = 0; c < cmdCount; ++c ) {
                if ( cmds[c].playerId == p ) {
                    sim_apply_command( sim, scratch, cmds[c] );
                }
            }
        }
    }

    // 3. Rebuild deterministic spatial hash grid
    SpatialGrid grid = spatial_grid_alloc( scratch );
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        if ( sim.entities[i].alive ) {
            spatial_grid_insert( grid, (int16_t) i, sim.entities[i].pos );
        }
    }

    // 4. Update buildings (training queues)
    sim_update_buildings( sim );

    // 5. Update units (AI, harvesting, building, combat, steering & collision)
    sim_update_units( sim, scratch, grid );

    // 6. Update projectiles
    sim_update_projectiles( sim );

    // 7. Cleanup deaths & victory checks
    sim_cleanup_deaths( sim );

    // 8. Advance tick & update deterministic state checksum
    sim.tick++;
    sim.lastStateHash = sim_compute_hash( sim );
}
