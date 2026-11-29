#pragma once

#include "core/rt_defs.h"
#include "core/rt_fixed.h"
#include "core/rt_memory.h"
#include "sim/rt_map.h"

#include <cstdint>

/*
===============================================================================
Hybrid Pathfinding: Cached Flow Fields (groups) + Octile A* with String Pulling
Plus deterministic Spatial Hash Grid for steering and combat queries
===============================================================================
*/
constexpr int32_t FLOW_CACHE_SLOTS = 16;
constexpr int32_t MAX_PATH_WAYPOINTS = 32;
constexpr int32_t SPATIAL_CELL_PX = 64;
constexpr int32_t SPATIAL_GRID_W = MAP_WORLD_W / SPATIAL_CELL_PX; // 32
constexpr int32_t SPATIAL_GRID_H = MAP_WORLD_H / SPATIAL_CELL_PX; // 32

struct FlowFieldSlot {
    bool        valid;
    int32_t     goalWx;
    int32_t     goalWy;
    uint8_t     clearanceNeeded;
    uint32_t    obstacleVersion;
    uint32_t    lastUsedTick;

    uint16_t    dist[MAP_WALK_W * MAP_WALK_H];
    int8_t      dirX[MAP_WALK_W * MAP_WALK_H]; // -127..127
    int8_t      dirY[MAP_WALK_W * MAP_WALK_H]; // -127..127
};

struct FlowFieldCache {
    FlowFieldSlot * slots; // array of FLOW_CACHE_SLOTS allocated from permanent Arena
};

struct UnitPath {
    FixVec2 waypoints[MAX_PATH_WAYPOINTS];
    uint8_t count;
    uint8_t current;
};

struct SpatialGrid {
    int16_t * cellHead; // SPATIAL_GRID_W * SPATIAL_GRID_H
    int16_t * nextIdx;  // MAX_ENTITIES
};

void            flow_cache_init( FlowFieldCache & cache, Arena & permArena );
void            flow_cache_clear( FlowFieldCache & cache );
int8_t          flow_cache_get_or_build( FlowFieldCache & cache, const SimMap & map, Arena & scratch, int32_t goalWx, int32_t goalWy, uint8_t clearanceNeeded, uint32_t currentTick );
FixVec2         flow_field_sample( const FlowFieldCache & cache, int8_t slotIdx, FixVec2 pos );
bool            flow_field_is_valid( const FlowFieldCache & cache, int8_t slotIdx, uint32_t obstacleVersion );

bool            path_find_astar( const SimMap & map, Arena & scratch, FixVec2 startPos, FixVec2 goalPos, uint8_t clearanceNeeded, UnitPath & outPath );

SpatialGrid     spatial_grid_alloc( Arena & scratch );
void            spatial_grid_insert( SpatialGrid & grid, int16_t entityIndex, FixVec2 pos );
void            spatial_grid_bounds( FixVec2 center, Fixed radius, int32_t & minCx, int32_t & minCy, int32_t & maxCx, int32_t & maxCy );
