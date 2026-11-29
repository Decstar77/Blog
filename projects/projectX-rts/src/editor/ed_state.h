#pragma once

#include "core/rt_defs.h"
#include "sim/rt_map.h"
#include "sim/rt_map_io.h"

#include <cstdint>
#include <raylib.h>
#include <string>
#include <vector>

/*
===============================================================================
RTSEditor State, Brushes, Symmetry, Undo/Redo & Map File Operations
===============================================================================
*/
enum EditorTool : uint8_t {
    Tool_Terrain = 0,
    Tool_Mineral,
    Tool_Geyser,
    Tool_StartLocation,
    Tool_Marine,
    Tool_Eraser,
};

enum SymmetryMode : uint8_t {
    Sym_None = 0,
    Sym_Rotational180,
    Sym_MirrorX,
    Sym_MirrorY,
};

struct EditorState {
    MapAsset                 map;
    SimMap                   previewSimMap;

    std::string              currentFilePath;
    char                     fileNameBuf[128];
    bool                     dirty;

    EditorTool               activeTool;
    TileTerrain              activeTerrain;
    int32_t                  brushRadius; // 0=1x1, 1=3x3, 2=5x5
    SymmetryMode             symmetry;
    uint8_t                  activeStartPlayer;
    int32_t                  mineralAmount;
    int32_t                  geyserAmount;

    bool                     showBuildGrid;
    bool                     showWalkClearance;
    bool                     showStartFootprints;

    Camera2D                 cam;
    bool                     paintingStroke;

    std::vector<MapAsset>    undoStack;
    std::vector<MapAsset>    redoStack;

    std::vector<std::string> mapFiles;
    std::string              statusText;
    float                    statusTimer;
    uint32_t                 animTick;
};

void    editor_init( EditorState & ed, int screenW, int screenH );
void    editor_rebuild_preview( EditorState & ed );
void    editor_set_status( EditorState & ed, const std::string & msg, float duration = 3.5f );
void    editor_refresh_map_list( EditorState & ed );

void    editor_push_undo( EditorState & ed );
void    editor_undo( EditorState & ed );
void    editor_redo( EditorState & ed );

void    editor_new_map( EditorState & ed, TileTerrain fill = Terrain_Grass );
void    editor_load_default_skirmish( EditorState & ed );
void    editor_load_test_map( EditorState & ed );
bool    editor_save_map( EditorState & ed, const char * filePath );
bool    editor_load_map( EditorState & ed, const char * filePath );

void    editor_apply_tool_at( EditorState & ed, int32_t bx, int32_t by );
void    editor_reset_camera( EditorState & ed, int screenW, int screenH );
