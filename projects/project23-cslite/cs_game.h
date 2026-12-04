#pragma once

#include "cs_lib.h"


#include <cstdint>

/*
===============================================================================
===============================================================================
*/

constexpr float CS_DT               = 1.0f / 60.0f;    // seconds per cs_step
constexpr int   CS_MAP_WIDTH        = 32;               // tiles
constexpr int   CS_MAP_HEIGHT       = 24;               // tiles
constexpr int   CS_MAX_PLAYERS_PER_TEAM = 5;
constexpr int   CS_MAX_PLAYERS          = CS_MAX_PLAYERS_PER_TEAM * 2;  // up to 5v5
constexpr int   CS_MAX_BULLETS          = 128;
constexpr int   CS_MAX_TRACERS          = 128;
constexpr int   CS_MAX_TICKS            = 60 * 60;                      // 60s round, then draw

constexpr float CS_PLAYER_RADIUS    = 0.35f;
constexpr float CS_PLAYER_SPEED     = 5.0f;             // units/s
constexpr int   CS_PLAYER_HEALTH    = 100;
constexpr float CS_SHOOT_COOLDOWN   = 0.25f;            // s
constexpr float CS_BULLET_SPEED     = 360.0f;           // units/s (6 tiles/frame: ~2-5 frames across map)
constexpr float CS_BULLET_RADIUS    = 0.08f;
constexpr int   CS_BULLET_DAMAGE    = 20;
constexpr float CS_TRACER_DURATION  = 0.08f;            // s, visual fade for bullet streaks
constexpr float CS_BOMB_PLANT_TIME  = 3.0f;             // s, hold interact on site to plant
constexpr float CS_BOMB_DEFUSE_TIME = 5.0f;             // s, hold interact near bomb to defuse
constexpr float CS_BOMB_FUSE_TIME   = 25.0f;            // s, time from plant to explosion
constexpr float CS_BOMB_PICKUP_RADIUS = 0.85f;          // tiles, T auto-pickup radius for dropped bomb
constexpr float CS_BOMB_DEFUSE_RADIUS = 1.25f;          // tiles, CT max distance to defuse
constexpr float CS_PI               = 3.14159265f;
constexpr float CS_TURN_SPEED       = 2.0f * CS_PI;    // rad/s at rotation = +-1 (one full turn per second)

/*
===============================================================================
===============================================================================
*/
struct PlayerAction {
    bool moveLeft;
    bool moveRight;
    bool moveUp;
    bool moveDown;
    bool shoot;
    bool interact;      // hold to plant (Red/T on site with bomb) or defuse (Blue/CT near planted bomb)
    float rotation;     // turn input in [-1, 1]: +1 = full speed CW, -1 = full speed CCW (clamped)
};

struct Player {
    int playerNumber;   // 0 .. playerCount - 1
    int team;           // 0 (Blue) or 1 (Red)
    int health;
    Vec2 pos;
    float rotation;
    float shootCooldown;
};

struct Bullet {
    Vec2 pos;
    Vec2 vel;
    int owner;          // playerNumber of the shooter
    int team;           // team of the shooter (no friendly fire)
};

struct Tracer {
    Vec2 start;
    Vec2 end;
    float timeLeft;
};

enum class Tile : uint8_t {
    Empty,
    Wall,
    SiteA,
    SiteB,
};

enum class GameMode : uint8_t {
    Elimination,
    Defusal,
};

enum class BombState : uint8_t {
    None,
    Carried,
    Dropped,
    Planted,
    Defused,
    Exploded,
};

struct Bomb {
    BombState state;
    Vec2 pos;               // tracks carrier when Carried, ground location when Dropped/Planted
    int carrier;            // playerNumber carrying the bomb when Carried, else -1
    int activeActor;        // playerNumber currently planting or defusing, else -1
    float actionProgress;   // 0..1 progress of active plant or defuse
    float fuseTimer;        // seconds remaining until explosion once Planted
    Tile plantedSite;       // Tile::SiteA or Tile::SiteB once Planted, else Tile::Empty
};

enum class MapId : uint8_t {
    Empty,
    Pillars,
    Corridors,
    Wingman,                // Defusal: 1 bomb site (A), tuned for 2v2-3v3
    Dust,                   // Defusal: 2 bomb sites (A/B), tuned for 5v5
    Count,
};

struct Map {
    MapId id;
    int width;
    int height;
    Tile * tiles;       // width * height, row-major, allocated from the game arena
};

struct CSGame {
    Arena arena;        // owns map tiles, bullets, and tracers; reset by cs_new_game
    GameMode mode;
    Map map;
    Player players[ CS_MAX_PLAYERS ];
    int playersPerTeam;
    int playerCount;
    Bomb bomb;
    Bullet * bullets;   // CS_MAX_BULLETS slots
    int bulletCount;
    Tracer * tracers;   // CS_MAX_TRACERS slots (visual streaks)
    int tracerCount;
    int tick;
};

void            cs_new_game( CSGame & cs, MapId mapId = MapId::Empty, int playersPerTeam = 0 ); // 0 = map default team size
void            cs_free( CSGame & cs );
void            cs_step( CSGame & cs, const PlayerAction * actions );   // actions[ cs.playerCount ]
void            cs_step( CSGame & cs, PlayerAction p1, PlayerAction p2 ); // 1v1 convenience wrapper
bool            cs_is_terminal( const CSGame & cs, int & winner );      // winner team: 0 (Blue/CT) / 1 (Red/T), or -1 for a draw
Tile            cs_map_get( const Map & map, int x, int y );            // out of bounds reads as Wall
const char *    cs_map_name( MapId mapId );
GameMode        cs_map_mode( MapId mapId );
int             cs_map_default_team_size( MapId mapId );
float           cs_turn_toward( float facing, float targetAngle );      // rotation input in [-1, 1] that turns facing toward targetAngle

// Renderin
constexpr int   CS_TILE_PIXELS = 28;
void            cs_render( const CSGame & cs );
PlayerAction    cs_input_from_keyboard( const CSGame & cs, int playerNumber );   // WASD + mouse aim + LMB + E (plant/defuse)
