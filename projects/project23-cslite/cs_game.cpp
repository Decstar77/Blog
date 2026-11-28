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
        default:                return "Unknown";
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
            assert( c == '#' || c == '.' );
            map.tiles[ y * CS_MAP_WIDTH + x ] = ( c == '#' ) ? Tile::Wall : Tile::Empty;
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
        default:                assert( false && "Invalid MapId" ); return map_create_empty( arena, CS_MAP_WIDTH, CS_MAP_HEIGHT );
    }
}

/*
==========================
==========================
*/
void cs_new_game( CSGame & cs, MapId mapId ) {
    if ( cs.arena.base == nullptr ) {
        cs.arena = arena_create( MEGABYTES( 1 ) );
    } else {
        arena_reset( cs.arena );
    }

    cs.map = map_create( cs.arena, mapId );
    cs.bullets = arena_push_array<Bullet>( cs.arena, CS_MAX_BULLETS );
    cs.bulletCount = 0;
    cs.tracers = arena_push_array<Tracer>( cs.arena, CS_MAX_TRACERS );
    cs.tracerCount = 0;
    cs.tick = 0;

    // Spawn facing each other on opposite sides of the map
    float midY = CS_MAP_HEIGHT * 0.5f;
    cs.players[ 0 ] = { 0, CS_PLAYER_HEALTH, { 3.0f, midY }, 0.0f, 0.0f };
    cs.players[ 1 ] = { 1, CS_PLAYER_HEALTH, { CS_MAP_WIDTH - 3.0f, midY }, CS_PI, 0.0f };

    assert( cs_map_get( cs.map, (int) floorf( cs.players[ 0 ].pos.x ), (int) floorf( cs.players[ 0 ].pos.y ) ) == Tile::Empty );
    assert( cs_map_get( cs.map, (int) floorf( cs.players[ 1 ].pos.x ), (int) floorf( cs.players[ 1 ].pos.y ) ) == Tile::Empty );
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

        for ( Player & p : cs.players ) {
            if ( p.playerNumber == b.owner || p.health <= 0 ) {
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
void cs_step( CSGame & cs, PlayerAction p1, PlayerAction p2 ) {
    int winner;
    if ( cs_is_terminal( cs, winner ) ) {
        return;
    }

    update_tracers( cs );
    player_apply_action( cs, cs.players[ 0 ], p1 );
    player_apply_action( cs, cs.players[ 1 ], p2 );
    update_bullets( cs );
    cs.tick++;
}

/*
==========================
==========================
*/
bool cs_is_terminal( const CSGame & cs, int & winner ) {
    bool dead0 = cs.players[ 0 ].health <= 0;
    bool dead1 = cs.players[ 1 ].health <= 0;

    winner = -1;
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
    const Color playerColors[ 2 ] = { { 80, 160, 255, 255 }, { 255, 90, 80, 255 } };

    ClearBackground( floorColor );

    // Map
    for ( int y = 0; y < cs.map.height; y++ ) {
        for ( int x = 0; x < cs.map.width; x++ ) {
            int px = x * CS_TILE_PIXELS;
            int py = y * CS_TILE_PIXELS;
            if ( cs_map_get( cs.map, x, y ) == Tile::Wall ) {
                DrawRectangle( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, wallColor );
            } else {
                DrawRectangleLines( px, py, CS_TILE_PIXELS, CS_TILE_PIXELS, gridColor );
            }
        }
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

    // Players
    for ( const Player & p : cs.players ) {
        Vector2 centre = to_screen( p.pos );
        float r = CS_PLAYER_RADIUS * CS_TILE_PIXELS;
        Color c = p.health > 0 ? playerColors[ p.playerNumber ] : GRAY;

        Vector2 barrelEnd = { centre.x + cosf( p.rotation ) * r * 1.6f, centre.y + sinf( p.rotation ) * r * 1.6f };
        DrawLineEx( centre, barrelEnd, 4.0f, c );
        DrawCircleV( centre, r, c );

        // Health bar
        float barW = r * 2.4f;
        float frac = fmaxf( 0.0f, (float) p.health / CS_PLAYER_HEALTH );
        Rectangle bg = { centre.x - barW * 0.5f, centre.y - r - 10.0f, barW, 4.0f };
        DrawRectangleRec( bg, DARKGRAY );
        DrawRectangleRec( { bg.x, bg.y, bg.width * frac, bg.height }, GREEN );
    }

    // HUD
    int screenW = cs.map.width * CS_TILE_PIXELS;
    float timeLeft = ( CS_MAX_TICKS - cs.tick ) * CS_DT;
    DrawText( TextFormat( "%.1fs", timeLeft ), 6, 6, 16, RAYWHITE );

    const char * mapHud = TextFormat( "Map: %s [1-3]", cs_map_name( cs.map.id ) );
    DrawText( mapHud, screenW - MeasureText( mapHud, 16 ) - 6, 6, 16, RAYWHITE );

    int winner;
    if ( cs_is_terminal( cs, winner ) ) {
        const char * msg = winner < 0 ? "Draw" : ( winner == 0 ? "Blue wins" : "Red wins" );
        int screenH = cs.map.height * CS_TILE_PIXELS;
        int w = MeasureText( msg, 40 );
        DrawText( msg, ( screenW - w ) / 2, screenH / 2 - 40, 40, RAYWHITE );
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

    Vector2 mouse = GetMousePosition();
    Vector2 centre = to_screen( p.pos );
    a.rotation = cs_turn_toward( p.rotation, atan2f( mouse.y - centre.y, mouse.x - centre.x ) );
    return a;
}
