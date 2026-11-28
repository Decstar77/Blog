#pragma once

#include "rt_cmd.h"
#include "rt_defs.h"
#include "rt_lockstep.h"
#include "rt_sim.h"

#include <raylib.h>

/*
===============================================================================
Camera, Selection, Control Groups & Modern RTS Input Controller
===============================================================================
*/
struct GameCamera {
    float x;
    float y;
};

struct SelectionSet {
    uint16_t count;
    EntityId ids[MAX_ENTITIES];
};

enum InputMode : uint8_t {
    InputMode_Normal = 0,
    InputMode_AttackMove,
    InputMode_Patrol,
    InputMode_BuildMenu,
    InputMode_BuildPlace,
};

struct GroundPing {
    bool    active;
    bool    isAttack;
    float   x;
    float   y;
    float   timer;
};

struct InputState {
    uint8_t         activePlayer;
    InputMode       mode;
    EntityKind      placingKind;

    SelectionSet    selection;
    SelectionSet    controlGroups[10];

    bool            draggingBox;
    Vector2         dragStartVirtual;
    Vector2         dragCurVirtual;

    bool            panningMiddle;
    Vector2         panLastVirtual;

    double          lastClickTime;
    EntityId        lastClickEntity;
    double          lastGroupTapTime[10];

    EntityId        hoveredEntity;
    uint16_t        hoveredResource;

    GroundPing      groundPing;
};

void    camera_center_on( GameCamera & cam, float worldX, float worldY );
void    camera_clamp( GameCamera & cam );

void    input_init( InputState & in, uint8_t playerId );
void    input_prune_selection( InputState & in, const SimState & sim );
bool    input_is_selected( const InputState & in, EntityId id );

// Issue commands programmatically (also called by HUD command card buttons)
void    input_emit_unit_cmd( InputState & in, LockstepSession & ls, CmdType type, int32_t targetX, int32_t targetY, EntityId targetEntity, uint16_t targetRes, uint8_t param, bool shiftQueue );
void    input_trigger_train( InputState & in, LockstepSession & ls, EntityKind unitKind );
void    input_trigger_build_mode( InputState & in, EntityKind buildingKind );
void    input_trigger_cancel_train( InputState & in, LockstepSession & ls, uint8_t slot );

void    input_update( InputState & in, GameCamera & cam, const SimState & sim, LockstepSession & ls, Vector2 mouseVirtual, float dt, bool hudConsumedMouse );
