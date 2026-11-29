#include "sim/rt_path.h"

#include <cstring>

static constexpr int32_t WALK_CELL_COUNT = MAP_WALK_W * MAP_WALK_H;
static constexpr uint16_t FLOW_UNREACHABLE = 0xFFFFu;

static constexpr int32_t DIR8_DX[8] = { 1, 1, 0, -1, -1, -1, 0, 1 };
static constexpr int32_t DIR8_DY[8] = { 0, 1, 1, 1, 0, -1, -1, -1 };
static constexpr int32_t DIR8_COST[8] = { 10, 14, 10, 14, 10, 14, 10, 14 };
// Pre-normalized direction vectors scaled to 127
static constexpr int8_t DIR8_NX[8] = { 127, 90, 0, -90, -127, -90, 0, 90 };
static constexpr int8_t DIR8_NY[8] = { 0, 90, 127, 90, 0, -90, -127, -90 };

struct MinHeapNode {
    uint16_t tileIdx;
    uint32_t priority;
};

/*
==========================
==========================
*/
static void heap_push( MinHeapNode * heap, int32_t & size, uint16_t tileIdx, uint32_t priority ) {
    int32_t i = size++;
    heap[i] = { tileIdx, priority };
    while ( i > 0 ) {
        int32_t parent = ( i - 1 ) >> 1;
        if ( heap[parent].priority <= heap[i].priority ) {
            break;
        }
        MinHeapNode tmp = heap[parent];
        heap[parent] = heap[i];
        heap[i] = tmp;
        i = parent;
    }
}

/*
==========================
==========================
*/
static MinHeapNode heap_pop( MinHeapNode * heap, int32_t & size ) {
    MinHeapNode root = heap[0];
    heap[0] = heap[--size];
    int32_t i = 0;
    for ( ;; ) {
        int32_t left = ( i << 1 ) + 1;
        int32_t right = left + 1;
        int32_t smallest = i;
        if ( left < size && heap[left].priority < heap[smallest].priority ) {
            smallest = left;
        }
        if ( right < size && heap[right].priority < heap[smallest].priority ) {
            smallest = right;
        }
        if ( smallest == i ) {
            break;
        }
        MinHeapNode tmp = heap[i];
        heap[i] = heap[smallest];
        heap[smallest] = tmp;
        i = smallest;
    }
    return root;
}

/*
==========================
==========================
*/
void flow_cache_init( FlowFieldCache & cache, Arena & permArena ) {
    cache.slots = arena_push_array<FlowFieldSlot>( permArena, FLOW_CACHE_SLOTS );
}

/*
==========================
==========================
*/
void flow_cache_clear( FlowFieldCache & cache ) {
    if ( cache.slots == nullptr ) {
        return;
    }
    for ( int32_t i = 0; i < FLOW_CACHE_SLOTS; ++i ) {
        cache.slots[i].valid = false;
    }
}

/*
==========================
==========================
*/
bool flow_field_is_valid( const FlowFieldCache & cache, int8_t slotIdx, uint32_t obstacleVersion ) {
    if ( cache.slots == nullptr || slotIdx < 0 || slotIdx >= FLOW_CACHE_SLOTS ) {
        return false;
    }
    const FlowFieldSlot & slot = cache.slots[slotIdx];
    return slot.valid && slot.obstacleVersion == obstacleVersion;
}

/*
==========================
Builds a Dijkstra integration field + smooth vector field on the 128x128 walk grid.
Uses only scratch Arena memory.
==========================
*/
int8_t flow_cache_get_or_build( FlowFieldCache & cache, const SimMap & map, Arena & scratch, int32_t goalWx, int32_t goalWy, uint8_t clearanceNeeded, uint32_t currentTick ) {
    if ( cache.slots == nullptr ) {
        return -1;
    }

    int32_t clampedWx = goalWx;
    int32_t clampedWy = goalWy;
    if ( !map_find_nearest_walkable( map, goalWx, goalWy, clearanceNeeded, clampedWx, clampedWy ) ) {
        // Fallback to clearance 1 if clearance 2 failed near a corner
        if ( clearanceNeeded > 1 && map_find_nearest_walkable( map, goalWx, goalWy, 1, clampedWx, clampedWy ) ) {
            clearanceNeeded = 1;
        } else {
            return -1;
        }
    }

    // Check cache hit
    int32_t lruIdx = 0;
    uint32_t oldestTick = 0xFFFFFFFFu;
    for ( int32_t i = 0; i < FLOW_CACHE_SLOTS; ++i ) {
        FlowFieldSlot & s = cache.slots[i];
        if ( s.valid && s.obstacleVersion == map.obstacleVersion &&
             s.goalWx == clampedWx && s.goalWy == clampedWy &&
             s.clearanceNeeded == clearanceNeeded ) {
            s.lastUsedTick = currentTick;
            return (int8_t) i;
        }
        if ( !s.valid || s.obstacleVersion != map.obstacleVersion ) {
            lruIdx = i;
            oldestTick = 0;
        } else if ( s.lastUsedTick < oldestTick ) {
            oldestTick = s.lastUsedTick;
            lruIdx = i;
        }
    }

    FlowFieldSlot & slot = cache.slots[lruIdx];
    slot.valid = true;
    slot.goalWx = clampedWx;
    slot.goalWy = clampedWy;
    slot.clearanceNeeded = clearanceNeeded;
    slot.obstacleVersion = map.obstacleVersion;
    slot.lastUsedTick = currentTick;

    for ( int32_t i = 0; i < WALK_CELL_COUNT; ++i ) {
        slot.dist[i] = FLOW_UNREACHABLE;
        slot.dirX[i] = 0;
        slot.dirY[i] = 0;
    }

    ArenaMark mark = arena_mark( scratch );
    MinHeapNode * heap = arena_push_array<MinHeapNode>( scratch, WALK_CELL_COUNT * 2 );
    int32_t heapSize = 0;

    uint16_t startIdx = (uint16_t) map_walk_idx( clampedWx, clampedWy );
    slot.dist[startIdx] = 0;
    heap_push( heap, heapSize, startIdx, 0 );

    while ( heapSize > 0 ) {
        MinHeapNode cur = heap_pop( heap, heapSize );
        if ( cur.priority > slot.dist[cur.tileIdx] ) {
            continue;
        }

        int32_t cx = cur.tileIdx % MAP_WALK_W;
        int32_t cy = cur.tileIdx / MAP_WALK_W;

        for ( int32_t d = 0; d < 8; ++d ) {
            int32_t nx = cx + DIR8_DX[d];
            int32_t ny = cy + DIR8_DY[d];
            if ( !map_is_walkable( map, nx, ny, clearanceNeeded ) ) {
                continue;
            }
            // No corner-cutting on diagonals
            if ( DIR8_DX[d] != 0 && DIR8_DY[d] != 0 ) {
                if ( !map_is_walkable( map, cx + DIR8_DX[d], cy, clearanceNeeded ) ||
                     !map_is_walkable( map, cx, cy + DIR8_DY[d], clearanceNeeded ) ) {
                    continue;
                }
            }

            uint16_t nIdx = (uint16_t) map_walk_idx( nx, ny );
            uint32_t newDist = (uint32_t) slot.dist[cur.tileIdx] + (uint32_t) DIR8_COST[d];
            if ( newDist < (uint32_t) slot.dist[nIdx] && newDist < FLOW_UNREACHABLE ) {
                slot.dist[nIdx] = (uint16_t) newDist;
                heap_push( heap, heapSize, nIdx, newDist );
            }
        }
    }

    // Build smooth vector field from integration field
    for ( int32_t wy = 0; wy < MAP_WALK_H; ++wy ) {
        for ( int32_t wx = 0; wx < MAP_WALK_W; ++wx ) {
            int32_t idx = map_walk_idx( wx, wy );
            if ( wx == clampedWx && wy == clampedWy ) {
                slot.dirX[idx] = 0;
                slot.dirY[idx] = 0;
                continue;
            }

            uint16_t bestDist = slot.dist[idx];
            int32_t bestDir = -1;

            // Even if this tile is low-clearance (e.g. clearance 1 for a Tank), point toward a reachable neighbor so it slides cleanly back into open space!
            if ( bestDist == FLOW_UNREACHABLE ) {
                uint16_t lowestNeighbor = FLOW_UNREACHABLE;
                for ( int32_t d = 0; d < 8; ++d ) {
                    int32_t nx = wx + DIR8_DX[d];
                    int32_t ny = wy + DIR8_DY[d];
                    if ( !map_in_walk_bounds( nx, ny ) ) {
                        continue;
                    }
                    uint16_t nd = slot.dist[map_walk_idx( nx, ny )];
                    if ( nd < lowestNeighbor ) {
                        lowestNeighbor = nd;
                        bestDir = d;
                    }
                }
                if ( bestDir >= 0 ) {
                    slot.dirX[idx] = DIR8_NX[bestDir];
                    slot.dirY[idx] = DIR8_NY[bestDir];
                }
                continue;
            }

            for ( int32_t d = 0; d < 8; ++d ) {
                int32_t nx = wx + DIR8_DX[d];
                int32_t ny = wy + DIR8_DY[d];
                if ( !map_in_walk_bounds( nx, ny ) ) {
                    continue;
                }
                if ( DIR8_DX[d] != 0 && DIR8_DY[d] != 0 ) {
                    if ( !map_is_walkable( map, wx + DIR8_DX[d], wy, clearanceNeeded ) ||
                         !map_is_walkable( map, wx, wy + DIR8_DY[d], clearanceNeeded ) ) {
                        continue;
                    }
                }
                uint16_t nd = slot.dist[map_walk_idx( nx, ny )];
                if ( nd < bestDist ) {
                    bestDist = nd;
                    bestDir = d;
                }
            }

            if ( bestDir >= 0 ) {
                // Blend with 4-way gradient when all 4 neighbors are reachable for silky non-grid motion
                bool canGrad = map_in_walk_bounds( wx - 1, wy ) && map_in_walk_bounds( wx + 1, wy ) &&
                               map_in_walk_bounds( wx, wy - 1 ) && map_in_walk_bounds( wx, wy + 1 );
                if ( canGrad ) {
                    uint16_t dL = slot.dist[map_walk_idx( wx - 1, wy )];
                    uint16_t dR = slot.dist[map_walk_idx( wx + 1, wy )];
                    uint16_t dU = slot.dist[map_walk_idx( wx, wy - 1 )];
                    uint16_t dD = slot.dist[map_walk_idx( wx, wy + 1 )];
                    if ( dL < FLOW_UNREACHABLE && dR < FLOW_UNREACHABLE &&
                         dU < FLOW_UNREACHABLE && dD < FLOW_UNREACHABLE ) {
                        int32_t gx = (int32_t) dL - (int32_t) dR;
                        int32_t gy = (int32_t) dU - (int32_t) dD;
                        if ( gx != 0 || gy != 0 ) {
                            FixVec2 gn = fxv_normalize( fxv_int( gx, gy ) );
                            slot.dirX[idx] = (int8_t) fx_round( fx_mul( gn.x, fx_from_int( 127 ) ) );
                            slot.dirY[idx] = (int8_t) fx_round( fx_mul( gn.y, fx_from_int( 127 ) ) );
                            continue;
                        }
                    }
                }
                slot.dirX[idx] = DIR8_NX[bestDir];
                slot.dirY[idx] = DIR8_NY[bestDir];
            }
        }
    }

    arena_restore( scratch, mark );
    return (int8_t) lruIdx;
}

/*
==========================
==========================
*/
FixVec2 flow_field_sample( const FlowFieldCache & cache, int8_t slotIdx, FixVec2 pos ) {
    if ( cache.slots == nullptr || slotIdx < 0 || slotIdx >= FLOW_CACHE_SLOTS ) {
        return FXV_ZERO;
    }
    const FlowFieldSlot & slot = cache.slots[slotIdx];
    if ( !slot.valid ) {
        return FXV_ZERO;
    }

    int32_t wx = 0;
    int32_t wy = 0;
    map_world_to_walk( pos, wx, wy );
    int32_t idx = map_walk_idx( wx, wy );
    int32_t dx = slot.dirX[idx];
    int32_t dy = slot.dirY[idx];
    if ( dx == 0 && dy == 0 ) {
        return FXV_ZERO;
    }

    return fxv_normalize( fxv_int( dx, dy ) );
}

/*
==========================
Octile heuristic for A*
==========================
*/
static inline uint32_t octile_heuristic( int32_t ax, int32_t ay, int32_t bx, int32_t by ) {
    int32_t dx = ax > bx ? ax - bx : bx - ax;
    int32_t dy = ay > by ? ay - by : by - ay;
    int32_t minD = dx < dy ? dx : dy;
    return (uint32_t) ( 10 * ( dx + dy ) - 6 * minD );
}

/*
==========================
Octile A* + LOS string pulling on the 128x128 walk grid
==========================
*/
bool path_find_astar( const SimMap & map, Arena & scratch, FixVec2 startPos, FixVec2 goalPos, uint8_t clearanceNeeded, UnitPath & outPath ) {
    outPath.count = 0;
    outPath.current = 0;

    int32_t sx = 0, sy = 0;
    int32_t gx = 0, gy = 0;
    map_world_to_walk( startPos, sx, sy );
    map_world_to_walk( goalPos, gx, gy );

    // Clamp start/goal to nearest walkable tile if needed
    if ( !map_is_walkable( map, sx, sy, clearanceNeeded ) ) {
        if ( !map_find_nearest_walkable( map, sx, sy, clearanceNeeded, sx, sy ) ) {
            clearanceNeeded = 1;
            if ( !map_find_nearest_walkable( map, sx, sy, 1, sx, sy ) ) {
                return false;
            }
        }
    }
    if ( !map_is_walkable( map, gx, gy, clearanceNeeded ) ) {
        if ( !map_find_nearest_walkable( map, gx, gy, clearanceNeeded, gx, gy ) ) {
            return false;
        }
    }

    // Fast path: direct line of sight
    if ( map_has_line_of_sight( map, sx, sy, gx, gy, clearanceNeeded ) ) {
        outPath.waypoints[0] = map_is_walkable( map, fx_to_int( goalPos.x ) / WALK_TILE_PX, fx_to_int( goalPos.y ) / WALK_TILE_PX, clearanceNeeded )
            ? goalPos
            : map_walk_to_world_center( gx, gy );
        outPath.count = 1;
        outPath.current = 0;
        return true;
    }

    ArenaMark mark = arena_mark( scratch );
    uint32_t * gScore = arena_push_array<uint32_t>( scratch, WALK_CELL_COUNT );
    uint16_t * parent = arena_push_array<uint16_t>( scratch, WALK_CELL_COUNT );
    uint8_t * closed = arena_push_array<uint8_t>( scratch, WALK_CELL_COUNT );
    MinHeapNode * heap = arena_push_array<MinHeapNode>( scratch, WALK_CELL_COUNT * 2 );

    for ( int32_t i = 0; i < WALK_CELL_COUNT; ++i ) {
        gScore[i] = 0xFFFFFFFFu;
        parent[i] = 0xFFFFu;
    }

    uint16_t startIdx = (uint16_t) map_walk_idx( sx, sy );
    uint16_t goalIdx = (uint16_t) map_walk_idx( gx, gy );
    int32_t heapSize = 0;

    gScore[startIdx] = 0;
    heap_push( heap, heapSize, startIdx, octile_heuristic( sx, sy, gx, gy ) );

    bool found = false;
    uint16_t closestIdx = startIdx;
    uint32_t closestH = octile_heuristic( sx, sy, gx, gy );

    int32_t maxExpansions = 4096;
    while ( heapSize > 0 && maxExpansions-- > 0 ) {
        MinHeapNode cur = heap_pop( heap, heapSize );
        if ( closed[cur.tileIdx] ) {
            continue;
        }
        closed[cur.tileIdx] = 1;

        if ( cur.tileIdx == goalIdx ) {
            found = true;
            break;
        }

        int32_t cx = cur.tileIdx % MAP_WALK_W;
        int32_t cy = cur.tileIdx / MAP_WALK_W;

        uint32_t h = octile_heuristic( cx, cy, gx, gy );
        if ( h < closestH ) {
            closestH = h;
            closestIdx = cur.tileIdx;
        }

        for ( int32_t d = 0; d < 8; ++d ) {
            int32_t nx = cx + DIR8_DX[d];
            int32_t ny = cy + DIR8_DY[d];
            if ( !map_is_walkable( map, nx, ny, clearanceNeeded ) ) {
                continue;
            }
            if ( DIR8_DX[d] != 0 && DIR8_DY[d] != 0 ) {
                if ( !map_is_walkable( map, cx + DIR8_DX[d], cy, clearanceNeeded ) ||
                     !map_is_walkable( map, cx, cy + DIR8_DY[d], clearanceNeeded ) ) {
                    continue;
                }
            }

            uint16_t nIdx = (uint16_t) map_walk_idx( nx, ny );
            if ( closed[nIdx] ) {
                continue;
            }

            uint32_t tentativeG = gScore[cur.tileIdx] + (uint32_t) DIR8_COST[d];
            if ( tentativeG < gScore[nIdx] ) {
                gScore[nIdx] = tentativeG;
                parent[nIdx] = cur.tileIdx;
                uint32_t fScore = tentativeG + octile_heuristic( nx, ny, gx, gy );
                heap_push( heap, heapSize, nIdx, fScore );
            }
        }
    }

    uint16_t endIdx = found ? goalIdx : closestIdx;
    if ( endIdx == startIdx ) {
        arena_restore( scratch, mark );
        return false;
    }

    // Reconstruct raw tile list in reverse on scratch arena
    uint16_t * rawTiles = arena_push_array<uint16_t>( scratch, 1024 );
    int32_t rawCount = 0;
    uint16_t walk = endIdx;
    while ( walk != startIdx && walk != 0xFFFFu && rawCount < 1024 ) {
        rawTiles[rawCount++] = walk;
        walk = parent[walk];
    }

    // Reverse into forward order: start -> ... -> end
    uint16_t * fwdTiles = arena_push_array<uint16_t>( scratch, 1025 );
    int32_t fwdCount = 0;
    fwdTiles[fwdCount++] = startIdx;
    for ( int32_t i = rawCount - 1; i >= 0; --i ) {
        fwdTiles[fwdCount++] = rawTiles[i];
    }

    // String-pulling via LOS raycast to produce minimal crisp waypoints
    int32_t anchor = 0;
    while ( anchor < fwdCount - 1 && outPath.count < MAX_PATH_WAYPOINTS ) {
        int32_t ax = fwdTiles[anchor] % MAP_WALK_W;
        int32_t ay = fwdTiles[anchor] / MAP_WALK_W;

        int32_t furthest = anchor + 1;
        for ( int32_t probe = fwdCount - 1; probe > anchor + 1; --probe ) {
            int32_t px = fwdTiles[probe] % MAP_WALK_W;
            int32_t py = fwdTiles[probe] / MAP_WALK_W;
            if ( map_has_line_of_sight( map, ax, ay, px, py, clearanceNeeded ) ) {
                furthest = probe;
                break;
            }
        }

        int32_t fx = fwdTiles[furthest] % MAP_WALK_W;
        int32_t fy = fwdTiles[furthest] / MAP_WALK_W;
        if ( furthest == fwdCount - 1 && found &&
             map_is_walkable( map, fx_to_int( goalPos.x ) / WALK_TILE_PX, fx_to_int( goalPos.y ) / WALK_TILE_PX, clearanceNeeded ) ) {
            outPath.waypoints[outPath.count++] = goalPos;
        } else {
            outPath.waypoints[outPath.count++] = map_walk_to_world_center( fx, fy );
        }
        anchor = furthest;
    }

    arena_restore( scratch, mark );
    return outPath.count > 0;
}

/*
==========================
==========================
*/
SpatialGrid spatial_grid_alloc( Arena & scratch ) {
    SpatialGrid grid = {};
    int32_t cellCount = SPATIAL_GRID_W * SPATIAL_GRID_H;
    grid.cellHead = arena_push_array<int16_t>( scratch, cellCount );
    grid.nextIdx = arena_push_array<int16_t>( scratch, MAX_ENTITIES );
    for ( int32_t i = 0; i < cellCount; ++i ) {
        grid.cellHead[i] = -1;
    }
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        grid.nextIdx[i] = -1;
    }
    return grid;
}

/*
==========================
==========================
*/
void spatial_grid_insert( SpatialGrid & grid, int16_t entityIndex, FixVec2 pos ) {
    int32_t cx = fx_to_int( pos.x ) / SPATIAL_CELL_PX;
    int32_t cy = fx_to_int( pos.y ) / SPATIAL_CELL_PX;
    if ( cx < 0 ) {
        cx = 0;
    } else if ( cx >= SPATIAL_GRID_W ) {
        cx = SPATIAL_GRID_W - 1;
    }
    if ( cy < 0 ) {
        cy = 0;
    } else if ( cy >= SPATIAL_GRID_H ) {
        cy = SPATIAL_GRID_H - 1;
    }
    int32_t cIdx = cy * SPATIAL_GRID_W + cx;
    grid.nextIdx[entityIndex] = grid.cellHead[cIdx];
    grid.cellHead[cIdx] = entityIndex;
}

/*
==========================
==========================
*/
void spatial_grid_bounds( FixVec2 center, Fixed radius, int32_t & minCx, int32_t & minCy, int32_t & maxCx, int32_t & maxCy ) {
    int32_t r = fx_to_int( radius ) + 1;
    int32_t x = fx_to_int( center.x );
    int32_t y = fx_to_int( center.y );

    minCx = ( x - r ) / SPATIAL_CELL_PX;
    minCy = ( y - r ) / SPATIAL_CELL_PX;
    maxCx = ( x + r ) / SPATIAL_CELL_PX;
    maxCy = ( y + r ) / SPATIAL_CELL_PX;

    if ( minCx < 0 ) {
        minCx = 0;
    }
    if ( minCy < 0 ) {
        minCy = 0;
    }
    if ( maxCx >= SPATIAL_GRID_W ) {
        maxCx = SPATIAL_GRID_W - 1;
    }
    if ( maxCy >= SPATIAL_GRID_H ) {
        maxCy = SPATIAL_GRID_H - 1;
    }
}
