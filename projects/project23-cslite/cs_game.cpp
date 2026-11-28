#include "cs_game.h"

#include "raylib.h"

#include <cassert>
#include <cmath>

/*
===============================================================================
===============================================================================
*/

// Symmetric cover arena: discrete cover blocks around mid and flanks
static constexpr char MAP_PILLARS[ CS_MAP_HEIGHT ][ CS_MAP_WIDTH + 1 ] = {
    "################################",
    "#..............................#",
    "#..............................#",
    "#......##..............##......#",
    "#......##..............##......#",
    "#..............................#",
    "#.............####.............#",
    "#.............####.............#",
    "#..............................#",
    "#.........##........##.........#",
    "#....##...##........##...##....#",
    "#....##........##........##....#",
    "#....##........##........##....#",
    "#....##...##........##...##....#",
    "#.........##........##.........#",
    "#..............................#",
    "#.............####.............#",
    "#.............####.............#",
    "#..............................#",
    "#......##..............##......#",
    "#......##..............##......#",
    "#..............................#",
    "#..............................#",
    "################################",
};

// Multi-lane tactical map: walled spawn rooms, flanking corridors, and a central room with L-covers
static constexpr char MAP_CORRIDORS[ CS_MAP_HEIGHT ][ CS_MAP_WIDTH + 1 ] = {
    "################################",
    "#......#.......##.......#......#",
    "#..............##..............#",
    "#..............................#",
    "#..............................#",
    "#......#................#......#",
    "#......#######....#######......#",
    "#......#................#......#",
    "#......#................#......#",
    "#......#....##....##....#......#",
    "#...........#......#...........#",
    "#..............##..............#",
    "#..............##..............#",
    "#...........#......#...........#",
    "#......#....##....##....#......#",
    "#......#................#......#",
    "#......#................#......#",
    "#......#######....#######......#",
    "#......#................#......#",
    "#..............................#",
    "#..............................#",
    "#..............##..............#",
    "#......#.......##.......#......#",
    "################################",
};

// Defusal (1 bomb site A, tuned for 2v2-3v3): CT defends Site A from left; T attacks via A-Main, Mid, or A-Short
static constexpr char MAP_WINGMAN[ CS_MAP_HEIGHT ][ CS_MAP_WIDTH + 1 ] = {
    "################################",
    "################################",
    "####........................####",
    "####........................####",
    "####.....##......##.........####",
    "####.....##......##.........####",
    "####.............##....###..####",
    "####...................#....####",
    "####..####...######....#.......#",
    "#......AAAAAA..#.......#.......#",
    "#......AAAAAA..#...##..........#",
    "#.....#AA##AA......##..........#",
    "#.....#AA##AA......##..........#",
    "#......AAAAAA..#...##..........#",
    "#......AAAAAA..#.......#.......#",
    "####..##...########....#.......#",
    "####...................#....####",
    "####.........##........###..####",
    "####.........##.............####",
    "####....##..................####",
    "####....##..................####",
    "####........................####",
    "################################",
    "################################",
};

// Defusal (2 bomb sites A/B, tuned for 5v5): classic 3-lane layout with A-Long, Mid connectors, and B-Tunnels
static constexpr char MAP_DUST[ CS_MAP_HEIGHT ][ CS_MAP_WIDTH + 1 ] = {
    "################################",
    "#..............................#",
    "#.....AAAAAA...................#",
    "#.....AAAAAA...........##......#",
    "#.....AA##AA....###....##......#",
    "#.....AAAAAA....#..............#",
    "#.....AAAAAA....#..............#",
    "#....####...#####....####......#",
    "#.......................#......#",
    "#....#....###....##.....#......#",
    "#....#....#......##............#",
    "#.........#....................#",
    "#.........#....................#",
    "#....#....#......##............#",
    "#....#....###....##.....#......#",
    "#.......................#......#",
    "#....####...#####....####......#",
    "#.....BBBBBB....#....#.........#",
    "#.....BBBBBB....#....#.........#",
    "#.....BB##BB...................#",
    "#.....BBBBBB...................#",
    "#.....BBBBBB....###....##......#",
    "#...............###....##......#",
    "################################",
};

/*
==========================
==========================
*/
Tile cs_map_get( const Map & map, int x, int y ) {
    if ( x < 0 || y < 0 || x >= map.width || y >= map.height ) {
        return Tile::Wall;
    }
    return map.tiles[ y * map.width + x ];
}

/*
==========================
==========================
*/
const char * cs_map_name( MapId mapId ) {
    switch ( mapId ) {
        case MapId::Empty:      return "Empty";
        case MapId::Pillars:    return "Pillars";
        case MapId::Corridors:  return "Corridors";
        case MapId::Wingman:    return "Wingman";
        case MapId::Dust:       return "Dust";
        default:                return "Unknown";
    }
}

/*
==========================
==========================
*/
GameMode cs_map_mode( MapId mapId ) {
    switch ( mapId ) {
        case MapId::Wingman:
        case MapId::Dust:
            return GameMode::Defusal;
        default:
            return GameMode::Elimination;
    }
}

/*
==========================
==========================
*/
int cs_map_default_team_size( MapId mapId ) {
    switch ( mapId ) {
        case MapId::Wingman:    return 3;
        case MapId::Dust:       return 5;
        default:                return 1;
    }
}

/*
==========================
==========================
*/
static Map map_create_empty( Arena & arena, int width, int height ) {
    Map map = {};
    map.id = MapId::Empty;
    map.width = width;
    map.height = height;
    map.tiles = arena_push_array<Tile>( arena, (size_t) width * height );

    for ( int y = 0; y < height; y++ ) {
        for ( int x = 0; x < width; x++ ) {
            bool border = x == 0 || y == 0 || x == width - 1 || y == height - 1;
            map.tiles[ y * width + x ] = border ? Tile::Wall : Tile::Empty;
        }
    }
    return map;
}

/*
==========================
==========================
*/
static Map map_create_from_ascii( Arena & arena, MapId id, const char ( &rows )[ CS_MAP_HEIGHT ][ CS_MAP_WIDTH + 1 ] ) {
    Map map = {};
    map.id = id;
    map.width = CS_MAP_WIDTH;
    map.height = CS_MAP_HEIGHT;
    map.tiles = arena_push_array<Tile>( arena, (size_t) CS_MAP_WIDTH * CS_MAP_HEIGHT );

    for ( int y = 0; y < CS_MAP_HEIGHT; y++ ) {
        for ( int x = 0; x < CS_MAP_WIDTH; x++ ) {
            char c = rows[ y ][ x ];
            Tile t = Tile::Empty;
            if ( c == '#' ) {
                t = Tile::Wall;
            } else if ( c == 'A' ) {
                t = Tile::SiteA;
            } else if ( c == 'B' ) {
                t = Tile::SiteB;
            } else {
                assert( c == '.' );
            }
            map.tiles[ y * CS_MAP_WIDTH + x ] = t;
        }
    }
    return map;
}

/*
==========================
==========================
*/
static Map map_create( Arena & arena, MapId mapId ) {
    switch ( mapId ) {
        case MapId::Empty:      return map_create_empty( arena, CS_MAP_WIDTH, CS_MAP_HEIGHT );
        case MapId::Pillars:    return map_create_from_ascii( arena, MapId::Pillars, MAP_PILLARS );
        case MapId::Corridors:  return map_create_from_ascii( arena, MapId::Corridors, MAP_CORRIDORS );
        case MapId::Wingman:    return map_create_from_ascii( arena, MapId::Wingman, MAP_WINGMAN );
        case MapId::Dust:       return map_create_from_ascii( arena, MapId::Dust, MAP_DUST );
        default:                assert( false && "Invalid MapId" ); return map_create_empty( arena, CS_MAP_WIDTH, CS_MAP_HEIGHT );
    }
}

/*
==========================
==========================
*/
void cs_new_game( CSGame & cs, MapId mapId, int playersPerTeam ) {
    if ( playersPerTeam <= 0 ) {
        playersPerTeam = cs_map_default_team_size( mapId );
    }
    assert( playersPerTeam >= 1 && playersPerTeam <= CS_MAX_PLAYERS_PER_TEAM );

    if ( cs.arena.base == nullptr ) {
        cs.arena = arena_create( MEGABYTES( 1 ) );
    } else {
        arena_reset( cs.arena );
    }

    cs.mode = cs_map_mode( mapId );
    cs.map = map_create( cs.arena, mapId );
    cs.bullets = arena_push_array<Bullet>( cs.arena, CS_MAX_BULLETS );
    cs.bulletCount = 0;
    cs.tracers = arena_push_array<Tracer>( cs.arena, CS_MAX_TRACERS );
    cs.tracerCount = 0;
    cs.tick = 0;
    cs.playersPerTeam = playersPerTeam;
    cs.playerCount = playersPerTeam * 2;

    // Symmetric staggered squad spawns behind spawn cover (team 1 mirrors team 0 horizontally)
    float midY = CS_MAP_HEIGHT * 0.5f;
    const Vec2 blueSpawns[ CS_MAX_PLAYERS_PER_TEAM ] = {
        { 3.0f, midY },
        { 3.4f, midY - 1.3f },
        { 3.4f, midY + 1.3f },
        { 2.0f, midY - 0.8f },
        { 2.0f, midY + 0.8f },
    };

    for ( int i = 0; i < playersPerTeam; i++ ) {
        Vec2 bluePos = blueSpawns[ i ];
        Vec2 redPos = { CS_MAP_WIDTH - bluePos.x, bluePos.y };

        cs.players[ i ] = { i, 0, CS_PLAYER_HEALTH, bluePos, 0.0f, 0.0f };
        cs.players[ playersPerTeam + i ] = { playersPerTeam + i, 1, CS_PLAYER_HEALTH, redPos, CS_PI, 0.0f };

        assert( cs_map_get( cs.map, (int) floorf( bluePos.x ), (int) floorf( bluePos.y ) ) != Tile::Wall );
        assert( cs_map_get( cs.map, (int) floorf( redPos.x ), (int) floorf( redPos.y ) ) != Tile::Wall );
    }

    // Initialize bomb for Defusal mode (assigned to Red/T slot 0)
    cs.bomb = {};
    cs.bomb.carrier = -1;
    cs.bomb.activeActor = -1;
    cs.bomb.plantedSite = Tile::Empty;
    if ( cs.mode == GameMode::Defusal ) {
        int carrier = playersPerTeam;
        cs.bomb.state = BombState::Carried;
        cs.bomb.carrier = carrier;
        cs.bomb.pos = cs.players[ carrier ].pos;
        cs.bomb.fuseTimer = CS_BOMB_FUSE_TIME;
    } else {
        cs.bomb.state = BombState::None;
    }
}

/*
==========================
==========================
*/
void cs_free( CSGame & cs ) {
    arena_free( cs.arena );
    cs = {};
}

/*
==========================
==========================
*/
static void collide_circle_with_walls( const Map & map, Vec2 & pos, float radius ) {
    int minX = (int) floorf( pos.x - radius );
    int maxX = (int) floorf( pos.x + radius );
    int minY = (int) floorf( pos.y - radius );
    int maxY = (int) floorf( pos.y + radius );

    for ( int ty = minY; ty <= maxY; ty++ ) {
        for ( int tx = minX; tx <= maxX; tx++ ) {
            if ( cs_map_get( map, tx, ty ) != Tile::Wall ) {
                continue;
            }

            // Closest point on the tile's box to the circle centre
            float cx = fminf( fmaxf( pos.x, (float) tx ), (float) tx + 1.0f );
            float cy = fminf( fmaxf( pos.y, (float) ty ), (float) ty + 1.0f );
            float dx = pos.x - cx;
            float dy = pos.y - cy;
            float distSq = dx * dx + dy * dy;

            if ( distSq >= radius * radius || distSq == 0.0f ) {
                // distSq == 0 means the centre is inside the tile; can't happen
                // at our speeds (one step moves less than the radius).
                continue;
            }

            float dist = sqrtf( distSq );
            float push = radius - dist;
            pos.x += dx / dist * push;
            pos.y += dy / dist * push;
        }
    }
}

/*
==========================
==========================
*/
static float wrap_angle( float a ) {
    a = fmodf( a + CS_PI, 2.0f * CS_PI );
    if ( a < 0.0f ) {
        a += 2.0f * CS_PI;
    }
    return a - CS_PI;
}

/*
==========================
==========================
*/
float cs_turn_toward( float facing, float targetAngle ) {
    float diff = wrap_angle( targetAngle - facing );
    float maxStep = CS_TURN_SPEED * CS_DT;
    return fminf( fmaxf( diff / maxStep, -1.0f ), 1.0f );   // proportional, so it doesn't overshoot near the target
}

/*
==========================
==========================
*/
static void player_apply_action( CSGame & cs, Player & player, const PlayerAction & action ) {
    if ( player.health <= 0 ) {
        return;
    }

    // Movement
    float mx = (float) action.moveRight - (float) action.moveLeft;
    float my = (float) action.moveDown - (float) action.moveUp;
    float len = sqrtf( mx * mx + my * my );
    if ( len > 0.0f ) {
        player.pos.x += mx / len * CS_PLAYER_SPEED * CS_DT;
        player.pos.y += my / len * CS_PLAYER_SPEED * CS_DT;
        collide_circle_with_walls( cs.map, player.pos, CS_PLAYER_RADIUS );
    }

    // Aim: rotation is a turn rate, clamped to the max turn speed. +y is down, so +angle is CW on screen.
    float turn = fminf( fmaxf( action.rotation, -1.0f ), 1.0f );
    player.rotation = wrap_angle( player.rotation + turn * CS_TURN_SPEED * CS_DT );

    // Shoot
    player.shootCooldown = fmaxf( 0.0f, player.shootCooldown - CS_DT );
    if ( action.shoot && player.shootCooldown <= 0.0f && cs.bulletCount < CS_MAX_BULLETS ) {
        Vec2 dir = { cosf( player.rotation ), sinf( player.rotation ) };

        Bullet & b = cs.bullets[ cs.bulletCount++ ];
        b.pos = player.pos;
        b.vel = { dir.x * CS_BULLET_SPEED, dir.y * CS_BULLET_SPEED };
        b.owner = player.playerNumber;
        b.team = player.team;

        player.shootCooldown = CS_SHOOT_COOLDOWN;
    }
}

/*
==========================
==========================
*/
// Returns t in [0, 1] of first Tile::Wall hit along start + delta * t, or > 1.0f if clear.
static float ray_wall_hit( const Map & map, Vec2 start, Vec2 delta ) {
    int tx = (int) floorf( start.x );
    int ty = (int) floorf( start.y );
    if ( cs_map_get( map, tx, ty ) == Tile::Wall ) {
        return 0.0f;
    }

    int stepX = delta.x > 0.0f ? 1 : -1;
    int stepY = delta.y > 0.0f ? 1 : -1;

    float tDeltaX = delta.x != 0.0f ? fabsf( 1.0f / delta.x ) : 1e30f;
    float tDeltaY = delta.y != 0.0f ? fabsf( 1.0f / delta.y ) : 1e30f;

    float tMaxX = 1e30f;
    if ( delta.x > 0.0f ) {
        tMaxX = ( (float) ( tx + 1 ) - start.x ) / delta.x;
    } else if ( delta.x < 0.0f ) {
        tMaxX = ( (float) tx - start.x ) / delta.x;
    }

    float tMaxY = 1e30f;
    if ( delta.y > 0.0f ) {
        tMaxY = ( (float) ( ty + 1 ) - start.y ) / delta.y;
    } else if ( delta.y < 0.0f ) {
        tMaxY = ( (float) ty - start.y ) / delta.y;
    }

    while ( tMaxX <= 1.0f || tMaxY <= 1.0f ) {
        float t;
        if ( tMaxX < tMaxY ) {
            t = tMaxX;
            tx += stepX;
            tMaxX += tDeltaX;
        } else {
            t = tMaxY;
            ty += stepY;
            tMaxY += tDeltaY;
        }

        if ( cs_map_get( map, tx, ty ) == Tile::Wall ) {
            return t;
        }
    }

    return 2.0f;
}

/*
==========================
==========================
*/
// Returns t in [0, 1] of first intersection with circle, or > 1.0f if no hit.
static float ray_circle_hit( Vec2 start, Vec2 delta, Vec2 center, float radius ) {
    float ocX = start.x - center.x;
    float ocY = start.y - center.y;
    float c = ocX * ocX + ocY * ocY - radius * radius;
    if ( c <= 0.0f ) {
        return 0.0f;
    }

    float a = delta.x * delta.x + delta.y * delta.y;
    if ( a <= 0.0f ) {
        return 2.0f;
    }

    float halfB = ocX * delta.x + ocY * delta.y;
    float disc = halfB * halfB - a * c;
    if ( disc < 0.0f ) {
        return 2.0f;
    }

    float t = ( -halfB - sqrtf( disc ) ) / a;
    return ( t >= 0.0f && t <= 1.0f ) ? t : 2.0f;
}

/*
==========================
==========================
*/
static void update_tracers( CSGame & cs ) {
    int i = 0;
    while ( i < cs.tracerCount ) {
        cs.tracers[ i ].timeLeft -= CS_DT;
        if ( cs.tracers[ i ].timeLeft <= 0.0f ) {
            cs.tracers[ i ] = cs.tracers[ --cs.tracerCount ];
        } else {
            i++;
        }
    }
}

/*
==========================
==========================
*/
static void update_bullets( CSGame & cs ) {
    const float hitRadius = CS_PLAYER_RADIUS + CS_BULLET_RADIUS;

    int i = 0;
    while ( i < cs.bulletCount ) {
        Bullet & b = cs.bullets[ i ];
        Vec2 start = b.pos;
        Vec2 delta = { b.vel.x * CS_DT, b.vel.y * CS_DT };

        float bestT = ray_wall_hit( cs.map, start, delta );
        Player * hitPlayer = nullptr;

        for ( int pi = 0; pi < cs.playerCount; pi++ ) {
            Player & p = cs.players[ pi ];
            if ( p.team == b.team || p.health <= 0 ) {
                continue;
            }
            float t = ray_circle_hit( start, delta, p.pos, hitRadius );
            if ( t < bestT ) {
                bestT = t;
                hitPlayer = &p;
            }
        }

        bool dead = bestT <= 1.0f;
        float segT = dead ? bestT : 1.0f;
        Vec2 end = { start.x + delta.x * segT, start.y + delta.y * segT };

        if ( cs.tracerCount < CS_MAX_TRACERS ) {
            cs.tracers[ cs.tracerCount++ ] = { start, end, CS_TRACER_DURATION };
        }

        if ( hitPlayer != nullptr ) {
            hitPlayer->health -= CS_BULLET_DAMAGE;
        }

        if ( dead ) {
            cs.bullets[ i ] = cs.bullets[ --cs.bulletCount ];   // swap-remove, re-check slot i
        } else {
            b.pos = end;
            i++;
        }
    }
}

/*
==========================
==========================
*/
static void resolve_player_collisions( CSGame & cs ) {
    const float minDist = 2.0f * CS_PLAYER_RADIUS;
    const float minDistSq = minDist * minDist;

    for ( int i = 0; i < cs.playerCount; i++ ) {
        Player & a = cs.players[ i ];
        if ( a.health <= 0 ) {
            continue;
        }
        for ( int j = i + 1; j < cs.playerCount; j++ ) {
            Player & b = cs.players[ j ];
            if ( b.health <= 0 ) {
                continue;
            }

            float dx = b.pos.x - a.pos.x;
            float dy = b.pos.y - a.pos.y;
            float distSq = dx * dx + dy * dy;
            if ( distSq >= minDistSq ) {
                continue;
            }

            float nx = 1.0f;
            float ny = 0.0f;
            float push = minDist * 0.5f;
            if ( distSq > 1e-8f ) {
                float dist = sqrtf( distSq );
                nx = dx / dist;
                ny = dy / dist;
                push = ( minDist - dist ) * 0.5f;
            }

            a.pos.x -= nx * push;
            a.pos.y -= ny * push;
            b.pos.x += nx * push;
            b.pos.y += ny * push;
            collide_circle_with_walls( cs.map, a.pos, CS_PLAYER_RADIUS );
            collide_circle_with_walls( cs.map, b.pos, CS_PLAYER_RADIUS );
        }
    }
}

/*
==========================
==========================
*/
static bool is_bomb_site( Tile t ) {
    return t == Tile::SiteA || t == Tile::SiteB;
}

/*
==========================
==========================
*/
// Advances active plant/defuse channels before movement; returns playerNumber frozen while channeling, or -1.
static int update_bomb_pre_move( CSGame & cs, const PlayerAction * actions ) {
    Bomb & bomb = cs.bomb;

    if ( bomb.state == BombState::Carried ) {
        const Player & carrier = cs.players[ bomb.carrier ];
        Tile site = cs_map_get( cs.map, (int) floorf( carrier.pos.x ), (int) floorf( carrier.pos.y ) );
        if ( carrier.health > 0 && is_bomb_site( site ) && actions[ bomb.carrier ].interact ) {
            bomb.activeActor = bomb.carrier;
            bomb.actionProgress += CS_DT / CS_BOMB_PLANT_TIME;
            if ( bomb.actionProgress >= 1.0f ) {
                bomb.state = BombState::Planted;
                bomb.pos = carrier.pos;
                bomb.plantedSite = site;
                bomb.carrier = -1;
                bomb.activeActor = -1;
                bomb.actionProgress = 0.0f;
                bomb.fuseTimer = CS_BOMB_FUSE_TIME;
                return -1;
            }
            return bomb.activeActor;
        }
        bomb.activeActor = -1;
        bomb.actionProgress = 0.0f;
        return -1;
    }

    if ( bomb.state == BombState::Planted ) {
        const float defuseRadSq = CS_BOMB_DEFUSE_RADIUS * CS_BOMB_DEFUSE_RADIUS;

        if ( bomb.activeActor != -1 ) {
            const Player & p = cs.players[ bomb.activeActor ];
            float dx = p.pos.x - bomb.pos.x;
            float dy = p.pos.y - bomb.pos.y;
            if ( p.health <= 0 || !actions[ bomb.activeActor ].interact || dx * dx + dy * dy > defuseRadSq ) {
                bomb.activeActor = -1;
                bomb.actionProgress = 0.0f;
            }
        }

        if ( bomb.activeActor == -1 ) {
            float bestDistSq = defuseRadSq;
            for ( int i = 0; i < cs.playerCount; i++ ) {
                const Player & p = cs.players[ i ];
                if ( p.team != 0 || p.health <= 0 || !actions[ i ].interact ) {
                    continue;
                }
                float dx = p.pos.x - bomb.pos.x;
                float dy = p.pos.y - bomb.pos.y;
                float distSq = dx * dx + dy * dy;
                if ( distSq <= bestDistSq ) {
                    bestDistSq = distSq;
                    bomb.activeActor = i;
                }
            }
        }

        if ( bomb.activeActor != -1 ) {
            bomb.actionProgress += CS_DT / CS_BOMB_DEFUSE_TIME;
            if ( bomb.actionProgress >= 1.0f ) {
                bomb.state = BombState::Defused;
                bomb.activeActor = -1;
                bomb.actionProgress = 1.0f;
                return -1;
            }
            return bomb.activeActor;
        }
    }

    return -1;
}

/*
==========================
==========================
*/
static void update_bomb_post_step( CSGame & cs ) {
    Bomb & bomb = cs.bomb;

    if ( bomb.state == BombState::Carried ) {
        const Player & carrier = cs.players[ bomb.carrier ];
        if ( carrier.health <= 0 ) {
            bomb.state = BombState::Dropped;
            bomb.pos = carrier.pos;
            bomb.carrier = -1;
            bomb.activeActor = -1;
            bomb.actionProgress = 0.0f;
        } else {
            bomb.pos = carrier.pos;
        }
        return;
    }

    if ( bomb.state == BombState::Dropped ) {
        const float pickupRadSq = CS_BOMB_PICKUP_RADIUS * CS_BOMB_PICKUP_RADIUS;
        for ( int i = 0; i < cs.playerCount; i++ ) {
            const Player & p = cs.players[ i ];
            if ( p.team != 1 || p.health <= 0 ) {
                continue;
            }
            float dx = p.pos.x - bomb.pos.x;
            float dy = p.pos.y - bomb.pos.y;
            if ( dx * dx + dy * dy <= pickupRadSq ) {
                bomb.state = BombState::Carried;
                bomb.carrier = i;
                bomb.pos = p.pos;
                break;
            }
        }
        return;
    }

    if ( bomb.state == BombState::Planted ) {
        if ( bomb.activeActor != -1 && cs.players[ bomb.activeActor ].health <= 0 ) {
            bomb.activeActor = -1;
            bomb.actionProgress = 0.0f;
        }

        bomb.fuseTimer -= CS_DT;
        if ( bomb.fuseTimer <= 0.0f ) {
            bomb.fuseTimer = 0.0f;
            bomb.state = BombState::Exploded;
            bomb.activeActor = -1;
            bomb.actionProgress = 0.0f;
        }
    }
}

/*
==========================
==========================
*/
void cs_step( CSGame & cs, const PlayerAction * actions ) {
    int winner;
    if ( cs_is_terminal( cs, winner ) ) {
        return;
    }

    update_tracers( cs );

    int channelingPlayer = -1;
    if ( cs.mode == GameMode::Defusal ) {
        channelingPlayer = update_bomb_pre_move( cs, actions );
    }

    for ( int i = 0; i < cs.playerCount; i++ ) {
        if ( i == channelingPlayer ) {
            PlayerAction frozen = {};
            frozen.rotation = actions[ i ].rotation;
            player_apply_action( cs, cs.players[ i ], frozen );
        } else {
            player_apply_action( cs, cs.players[ i ], actions[ i ] );
        }
    }

    resolve_player_collisions( cs );
    update_bullets( cs );

    if ( cs.mode == GameMode::Defusal ) {
        update_bomb_post_step( cs );
    }

    cs.tick++;
}

/*
==========================
==========================
*/
void cs_step( CSGame & cs, PlayerAction p1, PlayerAction p2 ) {
    assert( cs.playerCount == 2 );
    PlayerAction actions[ 2 ] = { p1, p2 };
    cs_step( cs, actions );
}

/*
==========================
==========================
*/
bool cs_is_terminal( const CSGame & cs, int & winner ) {
    int alive[ 2 ] = { 0, 0 };
    for ( int i = 0; i < cs.playerCount; i++ ) {
        if ( cs.players[ i ].health > 0 ) {
            alive[ cs.players[ i ].team ]++;
        }
    }

    bool dead0 = alive[ 0 ] == 0;
    bool dead1 = alive[ 1 ] == 0;
    winner = -1;

    if ( cs.mode == GameMode::Defusal ) {
        if ( cs.bomb.state == BombState::Defused ) {
            winner = 0;
            return true;
        }
        if ( cs.bomb.state == BombState::Exploded ) {
            winner = 1;
            return true;
        }
        if ( dead0 ) {
            // If all CTs die while bomb is planted, nobody can defuse -> T wins
            winner = ( dead1 && cs.bomb.state != BombState::Planted ) ? -1 : 1;
            return true;
        }
        if ( dead1 && cs.bomb.state != BombState::Planted ) {
            winner = 0;
            return true;
        }
        if ( cs.tick >= CS_MAX_TICKS && cs.bomb.state != BombState::Planted ) {
            winner = 0; // Round time expired before plant -> CT wins
            return true;
        }
        return false;
    }

    if ( dead0 && dead1 ) {
        return true;
    }
    if ( dead0 ) {
        winner = 1;
        return true;
    }
    if ( dead1 ) {
        winner = 0;
        return true;
    }
    return cs.tick >= CS_MAX_TICKS;
}

/*
===============================================================================
===============================================================================
*/

static Vector2 to_screen( Vec2 p ) {
    return { p.x * CS_TILE_PIXELS, p.y * CS_TILE_PIXELS };
}

/*
==========================
==========================
*/
void cs_render( const CSGame & cs ) {
    const Color floorColor = { 40, 44, 52, 255 };
    const Color gridColor = { 50, 55, 64, 255 };
    const Color wallColor = { 120, 124, 135, 255 };
    const Color siteFloorColor = { 74, 56, 46, 255 };
    const Color siteGridColor = { 104, 76, 58, 255 };
    const Color playerColors[ 2 ] = { { 80, 160, 255, 255 }, { 255, 90, 80, 255 } };

    ClearBackground( floorColor );

    // Map + track site centroids for A / B floor labels
    float siteAX = 0.0f, siteAY = 0.0f;
    float siteBX = 0.0f, siteBY = 0.0f;
    int siteACount = 0, siteBCount = 0;

    for ( int y = 0; y < cs.map.height; y++ ) {
        for ( int x = 0; x < cs.map.width; x++ ) {
            int px = x * CS_TILE_PIXELS;
            int py = y * CS_TILE_PIXELS;
            Tile t = cs_map_get( cs.map, x, y );
            if ( t == Tile::Wall ) {
                DrawRectangle( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, wallColor );
            } else if ( t == Tile::SiteA || t == Tile::SiteB ) {
                DrawRectangle( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, siteFloorColor );
                DrawRectangleLines( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, siteGridColor );
                if ( t == Tile::SiteA ) {
                    siteAX += x + 0.5f;
                    siteAY += y + 0.5f;
                    siteACount++;
                } else {
                    siteBX += x + 0.5f;
                    siteBY += y + 0.5f;
                    siteBCount++;
                }
            } else {
                DrawRectangleLines( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, gridColor );
            }
        }
    }

    if ( siteACount > 0 ) {
        Vector2 c = to_screen( { siteAX / siteACount, siteAY / siteACount } );
        int w = MeasureText( "A", 32 );
        DrawText( "A", (int) c.x - w / 2, (int) c.y - 16, 32, { 255, 195, 110, 110 } );
    }
    if ( siteBCount > 0 ) {
        Vector2 c = to_screen( { siteBX / siteBCount, siteBY / siteBCount } );
        int w = MeasureText( "B", 32 );
        DrawText( "B", (int) c.x - w / 2, (int) c.y - 16, 32, { 255, 195, 110, 110 } );
    }

    // Dropped or planted bomb on the ground
    if ( cs.bomb.state == BombState::Dropped || cs.bomb.state == BombState::Planted || cs.bomb.state == BombState::Defused ) {
        Vector2 bp = to_screen( cs.bomb.pos );
        Color c4Color = { 245, 175, 45, 255 };
        if ( cs.bomb.state == BombState::Planted ) {
            float blinkHz = cs.bomb.fuseTimer < 5.0f ? 6.0f : 2.0f;
            bool blink = fmodf( cs.bomb.fuseTimer * blinkHz, 1.0f ) < 0.5f;
            c4Color = blink ? RED : ORANGE;
            DrawCircleLinesV( bp, CS_BOMB_DEFUSE_RADIUS * CS_TILE_PIXELS, { 255, 120, 80, 60 } );
        } else if ( cs.bomb.state == BombState::Defused ) {
            c4Color = SKYBLUE;
        }
        DrawRectangle( (int) bp.x - 6, (int) bp.y - 5, 12, 10, c4Color );
        DrawRectangleLines( (int) bp.x - 6, (int) bp.y - 5, 12, 10, BLACK );
    }

    // Tracers & bullets
    for ( int i = 0; i < cs.tracerCount; i++ ) {
        const Tracer & tr = cs.tracers[ i ];
        float alpha = fminf( fmaxf( tr.timeLeft / CS_TRACER_DURATION, 0.0f ), 1.0f );
        Color c = { 255, 240, 140, (unsigned char) ( 220.0f * alpha ) };
        DrawLineEx( to_screen( tr.start ), to_screen( tr.end ), 2.0f, c );
    }
    for ( int i = 0; i < cs.bulletCount; i++ ) {
        DrawCircleV( to_screen( cs.bullets[ i ].pos ), CS_BULLET_RADIUS * CS_TILE_PIXELS, YELLOW );
    }

    // Players (dead first, so alive players always render cleanly on top)
    int aliveCount[ 2 ] = { 0, 0 };
    for ( int pass = 0; pass < 2; pass++ ) {
        bool drawAlive = pass == 1;
        for ( int i = 0; i < cs.playerCount; i++ ) {
            const Player & p = cs.players[ i ];
            bool alive = p.health > 0;
            if ( alive != drawAlive ) {
                continue;
            }
            if ( alive ) {
                aliveCount[ p.team ]++;
            }

            Vector2 centre = to_screen( p.pos );
            float r = CS_PLAYER_RADIUS * CS_TILE_PIXELS;
            Color c = alive ? playerColors[ p.team ] : GRAY;

            Vector2 barrelEnd = { centre.x + cosf( p.rotation ) * r * 1.6f, centre.y + sinf( p.rotation ) * r * 1.6f };
            DrawLineEx( centre, barrelEnd, 4.0f, c );
            DrawCircleV( centre, r, c );

            // Mark bomb carrier with an orange-gold ring
            if ( alive && cs.bomb.state == BombState::Carried && cs.bomb.carrier == p.playerNumber ) {
                DrawCircleLinesV( centre, r + 2.5f, GOLD );
            }

            if ( alive ) {
                // Health bar
                float barW = r * 2.4f;
                float frac = fmaxf( 0.0f, (float) p.health / CS_PLAYER_HEALTH );
                Rectangle bg = { centre.x - barW * 0.5f, centre.y - r - 10.0f, barW, 4.0f };
                DrawRectangleRec( bg, DARKGRAY );
                DrawRectangleRec( { bg.x, bg.y, bg.width * frac, bg.height }, GREEN );

                // Plant / defuse channel bar
                if ( cs.bomb.activeActor == p.playerNumber ) {
                    bool planting = cs.bomb.state == BombState::Carried;
                    Color barColor = planting ? ORANGE : SKYBLUE;
                    Rectangle pbg = { centre.x - barW * 0.6f, centre.y - r - 17.0f, barW * 1.2f, 5.0f };
                    DrawRectangleRec( pbg, BLACK );
                    DrawRectangleRec( { pbg.x, pbg.y, pbg.width * fminf( cs.bomb.actionProgress, 1.0f ), pbg.height }, barColor );
                }
            }
        }
    }

    // HUD
    int screenW = cs.map.width * CS_TILE_PIXELS;
    int screenH = cs.map.height * CS_TILE_PIXELS;
    if ( cs.bomb.state == BombState::Planted ) {
        const char * siteLabel = cs.bomb.plantedSite == Tile::SiteB ? "B" : "A";
        DrawText( TextFormat( "BOMB %s %.1fs", siteLabel, cs.bomb.fuseTimer ), 6, 6, 16, RED );
    } else {
        float timeLeft = fmaxf( 0.0f, ( CS_MAX_TICKS - cs.tick ) * CS_DT );
        DrawText( TextFormat( "%.1fs", timeLeft ), 6, 6, 16, RAYWHITE );
    }

    const char * scoreHud = TextFormat( "Blue %d  vs  %d Red", aliveCount[ 0 ], aliveCount[ 1 ] );
    DrawText( scoreHud, ( screenW - MeasureText( scoreHud, 16 ) ) / 2, 6, 16, RAYWHITE );

    const char * mapHud = TextFormat( "%dv%d | %s [1-5] [+/-]", cs.playersPerTeam, cs.playersPerTeam, cs_map_name( cs.map.id ) );
    DrawText( mapHud, screenW - MeasureText( mapHud, 16 ) - 6, 6, 16, RAYWHITE );

    if ( cs.bomb.activeActor != -1 ) {
        const char * actMsg = cs.bomb.state == BombState::Carried ? "PLANTING BOMB..." : "DEFUSING BOMB...";
        Color actCol = cs.bomb.state == BombState::Carried ? ORANGE : SKYBLUE;
        int w = MeasureText( actMsg, 18 );
        DrawText( actMsg, ( screenW - w ) / 2, screenH - 24, 18, actCol );
    }

    int winner;
    if ( cs_is_terminal( cs, winner ) ) {
        const char * msg = winner < 0 ? "Draw" : ( winner == 0 ? "Blue wins" : "Red wins" );
        if ( cs.mode == GameMode::Defusal ) {
            if ( cs.bomb.state == BombState::Defused ) {
                msg = "Blue wins - Bomb defused";
            } else if ( cs.bomb.state == BombState::Exploded ) {
                msg = "Red wins - Bomb exploded";
            } else if ( cs.tick >= CS_MAX_TICKS && winner == 0 ) {
                msg = "Blue wins - Time expired";
            }
        }
        int w = MeasureText( msg, 36 );
        DrawText( msg, ( screenW - w ) / 2, screenH / 2 - 40, 36, RAYWHITE );
        const char * hint = "Press R to restart";
        w = MeasureText( hint, 20 );
        DrawText( hint, ( screenW - w ) / 2, screenH / 2 + 10, 20, LIGHTGRAY );
    }
}

/*
==========================
==========================
*/
PlayerAction cs_input_from_keyboard( const CSGame & cs, int playerNumber ) {
    const Player & p = cs.players[ playerNumber ];

    PlayerAction a = {};
    a.moveLeft = IsKeyDown( KEY_A );
    a.moveRight = IsKeyDown( KEY_D );
    a.moveUp = IsKeyDown( KEY_W );
    a.moveDown = IsKeyDown( KEY_S );
    a.shoot = IsMouseButtonDown( MOUSE_BUTTON_LEFT );
    a.interact = IsKeyDown( KEY_E );

    Vector2 mouse = GetMousePosition();
    Vector2 centre = to_screen( p.pos );
    a.rotation = cs_turn_toward( p.rotation, atan2f( mouse.y - centre.y, mouse.x - centre.x ) );
    return a;
}
