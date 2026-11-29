#include "sim/rt_map.h"

#include <cstring>

/*
==========================
==========================
*/
void map_set_build_tile( SimMap & map, int32_t bx, int32_t by, TileTerrain terrain ) {
    if ( !map_in_build_bounds( bx, by ) ) {
        return;
    }
    map.buildTerrain[map_build_idx( bx, by )] = terrain;
    uint8_t blocked = ( terrain == Terrain_Cliff ) ? 1 : 0;
    int32_t wx0 = bx * WALK_PER_BUILD;
    int32_t wy0 = by * WALK_PER_BUILD;
    for ( int32_t dy = 0; dy < WALK_PER_BUILD; ++dy ) {
        for ( int32_t dx = 0; dx < WALK_PER_BUILD; ++dx ) {
            map.walkStaticBlocked[map_walk_idx( wx0 + dx, wy0 + dy )] = blocked;
        }
    }
}

/*
==========================
Helper to fill a rectangle symmetrically for both top-left and bottom-right halves
==========================
*/
static void map_paint_rect_sym( SimMap & map, int32_t x0, int32_t y0, int32_t x1, int32_t y1, TileTerrain terrain ) {
    for ( int32_t y = y0; y <= y1; ++y ) {
        for ( int32_t x = x0; x <= x1; ++x ) {
            map_set_build_tile( map, x, y, terrain );
            map_set_build_tile( map, MAP_BUILD_W - 1 - x, MAP_BUILD_H - 1 - y, terrain );
        }
    }
}

/*
==========================
==========================
*/
void map_recompute_clearance_region( SimMap & map, int32_t minWx, int32_t minWy, int32_t maxWx, int32_t maxWy ) {
    if ( minWx < 0 ) {
        minWx = 0;
    }
    if ( minWy < 0 ) {
        minWy = 0;
    }
    if ( maxWx >= MAP_WALK_W ) {
        maxWx = MAP_WALK_W - 1;
    }
    if ( maxWy >= MAP_WALK_H ) {
        maxWy = MAP_WALK_H - 1;
    }

    for ( int32_t wy = minWy; wy <= maxWy; ++wy ) {
        for ( int32_t wx = minWx; wx <= maxWx; ++wx ) {
            int32_t idx = map_walk_idx( wx, wy );
            if ( map.walkStaticBlocked[idx] != 0 || map.walkDynamicCount[idx] != 0 ) {
                map.walkClearance[idx] = 0;
                continue;
            }

            bool allNeighborsOpen = true;
            for ( int32_t dy = -1; dy <= 1 && allNeighborsOpen; ++dy ) {
                for ( int32_t dx = -1; dx <= 1; ++dx ) {
                    if ( dx == 0 && dy == 0 ) {
                        continue;
                    }
                    if ( map_is_walk_blocked( map, wx + dx, wy + dy ) ) {
                        allNeighborsOpen = false;
                        break;
                    }
                }
            }
            map.walkClearance[idx] = allNeighborsOpen ? 2 : 1;
        }
    }
}

/*
==========================
==========================
*/
void map_recompute_clearance( SimMap & map ) {
    map_recompute_clearance_region( map, 0, 0, MAP_WALK_W - 1, MAP_WALK_H - 1 );
}

/*
==========================
Symmetrical 2-player Brood War-inspired skirmish map (64x64 build tiles)
- P1 main: top-left (around 6..18, 6..18)
- P2 main: bottom-right (around 45..57, 45..57)
- Natural expansions + rocky ridge chokes in the center
==========================
*/
void map_init_skirmish_2p( SimMap & map, SimRng & rng ) {
    memset( &map, 0, sizeof( SimMap ) );

    for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
        for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            map.buildTerrain[idx] = Terrain_Grass;
            map.buildVariant[idx] = (uint8_t) ( sim_rng_next( rng ) & 3u );
        }
    }

    // Outer 1-tile cliff border
    for ( int32_t i = 0; i < MAP_BUILD_W; ++i ) {
        map_set_build_tile( map, i, 0, Terrain_Cliff );
        map_set_build_tile( map, i, MAP_BUILD_H - 1, Terrain_Cliff );
        map_set_build_tile( map, 0, i, Terrain_Cliff );
        map_set_build_tile( map, MAP_BUILD_W - 1, i, Terrain_Cliff );
    }

    // Stone roads / base floor aesthetics (autotiles seamlessly with Grass via Wang tileset)
    map_paint_rect_sym( map, 3, 3, 20, 20, Terrain_Stone );
    map_paint_rect_sym( map, 7, 7, 15, 14, Terrain_Metal );
    // Natural expansion pad
    map_paint_rect_sym( map, 22, 4, 34, 15, Terrain_Stone );
    // Center battlefield stone plaza
    map_paint_rect_sym( map, 24, 24, 39, 39, Terrain_Stone );

    // Main base protective ridge with a clean 4-build-tile wide choke (8 walk tiles) at x=16..19, y=21
    map_paint_rect_sym( map, 1, 21, 14, 22, Terrain_Cliff );
    map_paint_rect_sym( map, 21, 16, 22, 22, Terrain_Cliff );
    // Gap at x=15..20 (6 build tiles) and y=8..15 (8 build tiles toward natural)

    // Mid-map cliff pillars creating 3 strategic lanes + chokes (wide center + two side chokes)
    map_paint_rect_sym( map, 25, 19, 28, 22, Terrain_Cliff );
    map_paint_rect_sym( map, 14, 29, 17, 36, Terrain_Cliff );
    map_paint_rect_sym( map, 30, 29, 31, 31, Terrain_Cliff ); // small central LoS blocker (creates twin 3-4 tile lanes)

    // Side choke ridge (leaves a crisp 3-build-tile = 6-walk-tile choke near the edge)
    map_paint_rect_sym( map, 6, 32, 10, 34, Terrain_Cliff );

    map.obstacleVersion = 1;
    map_recompute_clearance( map );
}

/*
==========================
==========================
*/
bool map_can_place_building( const SimMap & map, int32_t bx, int32_t by, uint8_t tileW, uint8_t tileH ) {
    for ( int32_t dy = 0; dy < (int32_t) tileH; ++dy ) {
        for ( int32_t dx = 0; dx < (int32_t) tileW; ++dx ) {
            int32_t tx = bx + dx;
            int32_t ty = by + dy;
            if ( !map_in_build_bounds( tx, ty ) ) {
                return false;
            }
            int32_t idx = map_build_idx( tx, ty );
            if ( map.buildTerrain[idx] == Terrain_Cliff || map.buildBlocked[idx] != 0 ) {
                return false;
            }
        }
    }
    return true;
}

/*
==========================
==========================
*/
void map_stamp_footprint( SimMap & map, int32_t bx, int32_t by, uint8_t tileW, uint8_t tileH, bool add ) {
    for ( int32_t dy = 0; dy < (int32_t) tileH; ++dy ) {
        for ( int32_t dx = 0; dx < (int32_t) tileW; ++dx ) {
            int32_t tx = bx + dx;
            int32_t ty = by + dy;
            if ( !map_in_build_bounds( tx, ty ) ) {
                continue;
            }
            int32_t bIdx = map_build_idx( tx, ty );
            if ( add ) {
                map.buildBlocked[bIdx]++;
            } else if ( map.buildBlocked[bIdx] > 0 ) {
                map.buildBlocked[bIdx]--;
            }

            int32_t wx0 = tx * WALK_PER_BUILD;
            int32_t wy0 = ty * WALK_PER_BUILD;
            for ( int32_t wdy = 0; wdy < WALK_PER_BUILD; ++wdy ) {
                for ( int32_t wdx = 0; wdx < WALK_PER_BUILD; ++wdx ) {
                    int32_t wIdx = map_walk_idx( wx0 + wdx, wy0 + wdy );
                    if ( add ) {
                        map.walkDynamicCount[wIdx]++;
                    } else if ( map.walkDynamicCount[wIdx] > 0 ) {
                        map.walkDynamicCount[wIdx]--;
                    }
                }
            }
        }
    }

    int32_t minWx = bx * WALK_PER_BUILD - 2;
    int32_t minWy = by * WALK_PER_BUILD - 2;
    int32_t maxWx = ( bx + (int32_t) tileW ) * WALK_PER_BUILD + 1;
    int32_t maxWy = ( by + (int32_t) tileH ) * WALK_PER_BUILD + 1;
    map_recompute_clearance_region( map, minWx, minWy, maxWx, maxWy );
    map.obstacleVersion++;
}

/*
==========================
Expanding square ring search for the nearest walkable tile
==========================
*/
bool map_find_nearest_walkable( const SimMap & map, int32_t startWx, int32_t startWy, uint8_t clearanceNeeded, int32_t & outWx, int32_t & outWy ) {
    if ( map_is_walkable( map, startWx, startWy, clearanceNeeded ) ) {
        outWx = startWx;
        outWy = startWy;
        return true;
    }

    int32_t bestDistSq = 0x7FFFFFFF;
    bool found = false;

    for ( int32_t r = 1; r <= 24; ++r ) {
        for ( int32_t dy = -r; dy <= r; ++dy ) {
            for ( int32_t dx = -r; dx <= r; ++dx ) {
                if ( dx != -r && dx != r && dy != -r && dy != r ) {
                    continue;
                }
                int32_t nx = startWx + dx;
                int32_t ny = startWy + dy;
                if ( map_is_walkable( map, nx, ny, clearanceNeeded ) ) {
                    int32_t dsq = dx * dx + dy * dy;
                    if ( dsq < bestDistSq ) {
                        bestDistSq = dsq;
                        outWx = nx;
                        outWy = ny;
                        found = true;
                    }
                }
            }
        }
        if ( found ) {
            return true;
        }
    }

    return false;
}

/*
==========================
Supercover Bresenham line-of-sight check on walk grid (prevents corner clipping)
==========================
*/
bool map_has_line_of_sight( const SimMap & map, int32_t x0, int32_t y0, int32_t x1, int32_t y1, uint8_t clearanceNeeded ) {
    int32_t dx = x1 - x0;
    int32_t dy = y1 - y0;
    int32_t sx = dx >= 0 ? 1 : -1;
    int32_t sy = dy >= 0 ? 1 : -1;
    dx = dx >= 0 ? dx : -dx;
    dy = dy >= 0 ? dy : -dy;

    int32_t x = x0;
    int32_t y = y0;

    if ( !map_is_walkable( map, x, y, clearanceNeeded ) ) {
        return false;
    }

    int32_t err = dx - dy;
    while ( x != x1 || y != y1 ) {
        int32_t e2 = err * 2;
        int32_t prevX = x;
        int32_t prevY = y;
        bool stepX = false;
        bool stepY = false;

        if ( e2 > -dy ) {
            err -= dy;
            x += sx;
            stepX = true;
        }
        if ( e2 < dx ) {
            err += dx;
            y += sy;
            stepY = true;
        }

        // Prevent diagonal corner cutting
        if ( stepX && stepY ) {
            if ( !map_is_walkable( map, prevX + sx, prevY, clearanceNeeded ) ||
                 !map_is_walkable( map, prevX, prevY + sy, clearanceNeeded ) ) {
                return false;
            }
        }

        if ( !map_is_walkable( map, x, y, clearanceNeeded ) ) {
            return false;
        }
    }

    return true;
}
