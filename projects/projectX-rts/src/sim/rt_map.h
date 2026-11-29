#pragma once

#include "core/rt_defs.h"
#include "core/rt_fixed.h"

#include <cstdint>

/*
===============================================================================
Map terrain, build occupancy (32x32 px) and walk sub-grid (16x16 px)
===============================================================================
*/
enum TileTerrain : uint8_t {
    Terrain_Grass = 0,
    Terrain_Stone,
    Terrain_Dirt,
    Terrain_Metal,
    Terrain_Cliff, // unwalkable & unbuildable
};

struct SimMap {
    TileTerrain buildTerrain[MAP_BUILD_W * MAP_BUILD_H];
    uint8_t     buildVariant[MAP_BUILD_W * MAP_BUILD_H];
    uint8_t     buildBlocked[MAP_BUILD_W * MAP_BUILD_H]; // ref-count of buildings/resources

    uint8_t     walkStaticBlocked[MAP_WALK_W * MAP_WALK_H];
    uint8_t     walkDynamicCount[MAP_WALK_W * MAP_WALK_H];
    uint8_t     walkClearance[MAP_WALK_W * MAP_WALK_H]; // 0=blocked, 1=small, 2=large

    uint32_t    obstacleVersion;
};

void        map_init_skirmish_2p( SimMap & map, SimRng & rng );
void        map_set_build_tile( SimMap & map, int32_t bx, int32_t by, TileTerrain terrain );
void        map_recompute_clearance( SimMap & map );
void        map_recompute_clearance_region( SimMap & map, int32_t minWx, int32_t minWy, int32_t maxWx, int32_t maxWy );

inline bool map_in_build_bounds( int32_t bx, int32_t by ) {
    return bx >= 0 && bx < MAP_BUILD_W && by >= 0 && by < MAP_BUILD_H;
}

inline bool map_in_walk_bounds( int32_t wx, int32_t wy ) {
    return wx >= 0 && wx < MAP_WALK_W && wy >= 0 && wy < MAP_WALK_H;
}

inline int32_t map_build_idx( int32_t bx, int32_t by ) {
    return by * MAP_BUILD_W + bx;
}

inline int32_t map_walk_idx( int32_t wx, int32_t wy ) {
    return wy * MAP_WALK_W + wx;
}

inline void map_world_to_walk( FixVec2 pos, int32_t & outWx, int32_t & outWy ) {
    outWx = fx_to_int( pos.x ) / WALK_TILE_PX;
    outWy = fx_to_int( pos.y ) / WALK_TILE_PX;
    if ( outWx < 0 ) {
        outWx = 0;
    } else if ( outWx >= MAP_WALK_W ) {
        outWx = MAP_WALK_W - 1;
    }
    if ( outWy < 0 ) {
        outWy = 0;
    } else if ( outWy >= MAP_WALK_H ) {
        outWy = MAP_WALK_H - 1;
    }
}

inline FixVec2 map_walk_to_world_center( int32_t wx, int32_t wy ) {
    return fxv_int( wx * WALK_TILE_PX + WALK_TILE_PX / 2, wy * WALK_TILE_PX + WALK_TILE_PX / 2 );
}

inline void map_world_to_build( FixVec2 pos, int32_t & outBx, int32_t & outBy ) {
    outBx = fx_to_int( pos.x ) / BUILD_TILE_PX;
    outBy = fx_to_int( pos.y ) / BUILD_TILE_PX;
    if ( outBx < 0 ) {
        outBx = 0;
    } else if ( outBx >= MAP_BUILD_W ) {
        outBx = MAP_BUILD_W - 1;
    }
    if ( outBy < 0 ) {
        outBy = 0;
    } else if ( outBy >= MAP_BUILD_H ) {
        outBy = MAP_BUILD_H - 1;
    }
}

inline FixVec2 map_build_to_world_center( int32_t bx, int32_t by, uint8_t tileW, uint8_t tileH ) {
    int32_t cx = bx * BUILD_TILE_PX + ( (int32_t) tileW * BUILD_TILE_PX ) / 2;
    int32_t cy = by * BUILD_TILE_PX + ( (int32_t) tileH * BUILD_TILE_PX ) / 2;
    return fxv_int( cx, cy );
}

inline bool map_is_walk_blocked( const SimMap & map, int32_t wx, int32_t wy ) {
    if ( !map_in_walk_bounds( wx, wy ) ) {
        return true;
    }
    int32_t idx = map_walk_idx( wx, wy );
    return map.walkStaticBlocked[idx] != 0 || map.walkDynamicCount[idx] != 0;
}

inline bool map_is_walkable( const SimMap & map, int32_t wx, int32_t wy, uint8_t clearanceNeeded ) {
    if ( !map_in_walk_bounds( wx, wy ) ) {
        return false;
    }
    return map.walkClearance[map_walk_idx( wx, wy )] >= clearanceNeeded;
}

bool    map_can_place_building( const SimMap & map, int32_t bx, int32_t by, uint8_t tileW, uint8_t tileH );
void    map_stamp_footprint( SimMap & map, int32_t bx, int32_t by, uint8_t tileW, uint8_t tileH, bool add );
bool    map_find_nearest_walkable( const SimMap & map, int32_t startWx, int32_t startWy, uint8_t clearanceNeeded, int32_t & outWx, int32_t & outWy );
bool    map_has_line_of_sight( const SimMap & map, int32_t x0, int32_t y0, int32_t x1, int32_t y1, uint8_t clearanceNeeded );
