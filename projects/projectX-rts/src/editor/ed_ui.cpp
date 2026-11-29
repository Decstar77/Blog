#include "editor/ed_ui.h"
#include "core/rt_assets.h"
#include "gfx/rt_sprites.h"

#include <cstdio>
#include <imgui.h>
#include <string>

/*
==========================
==========================
*/
static const char * terrain_name( TileTerrain t ) {
    switch ( t ) {
        case Terrain_Grass: return "Grass (Wang)";
        case Terrain_Stone: return "Stone (Wang)";
        case Terrain_Dirt:  return "Dirt";
        case Terrain_Metal: return "Metal";
        case Terrain_Cliff: return "Cliff (Blocked)";
        default:            return "Unknown";
    }
}

/*
==========================
==========================
*/
void editor_draw_ui( EditorState & ed, int screenW, int screenH, int32_t hoverBx, int32_t hoverBy ) {
    // 1. Top Menu Bar
    if ( ImGui::BeginMainMenuBar() ) {
        if ( ImGui::BeginMenu( "File" ) ) {
            if ( ImGui::MenuItem( "New Empty Map (Grass)" ) ) {
                editor_new_map( ed, Terrain_Grass );
            }
            if ( ImGui::MenuItem( "Load Grass-Stone Test Map Template" ) ) {
                editor_load_test_map( ed );
            }
            if ( ImGui::MenuItem( "Load Default 2P Skirmish Template" ) ) {
                editor_load_default_skirmish( ed );
            }
            ImGui::Separator();
            if ( ImGui::MenuItem( "Save", "Ctrl+S" ) ) {
                std::string path = ed.currentFilePath.empty()
                    ? assets_path( ( std::string( "maps/" ) + ed.fileNameBuf ).c_str() )
                    : ed.currentFilePath;
                editor_save_map( ed, path.c_str() );
            }
            ImGui::EndMenu();
        }

        if ( ImGui::BeginMenu( "Edit" ) ) {
            if ( ImGui::MenuItem( "Undo", "Ctrl+Z", false, !ed.undoStack.empty() ) ) {
                editor_undo( ed );
            }
            if ( ImGui::MenuItem( "Redo", "Ctrl+Y", false, !ed.redoStack.empty() ) ) {
                editor_redo( ed );
            }
            ImGui::EndMenu();
        }

        if ( ImGui::BeginMenu( "View" ) ) {
            ImGui::MenuItem( "Build Grid (32px)", "G", &ed.showBuildGrid );
            ImGui::MenuItem( "Walk Clearance Heatmap", "C", &ed.showWalkClearance );
            ImGui::MenuItem( "Player Start Footprints", nullptr, &ed.showStartFootprints );
            ImGui::Separator();
            if ( ImGui::MenuItem( "Reset Camera", "R" ) ) {
                editor_reset_camera( ed, screenW, screenH );
            }
            ImGui::EndMenu();
        }

        ImGui::Separator();
        ImGui::TextDisabled( "%s%s", ed.map.name, ed.dirty ? " *" : "" );
        ImGui::EndMainMenuBar();
    }

    const float menuH = ImGui::GetFrameHeight();
    const float statusH = 26.0f;
    const float panelH = (float) screenH - menuH - statusH;

    // 2. Left Panel: Tools & Brushes
    ImGui::SetNextWindowPos( { 0.0f, menuH }, ImGuiCond_Always );
    ImGui::SetNextWindowSize( { 250.0f, panelH }, ImGuiCond_Always );
    ImGuiWindowFlags sideFlags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse;
    if ( ImGui::Begin( "Tools & Palette", nullptr, sideFlags ) ) {
        ImGui::TextUnformatted( "Active Tool" );
        const char * toolNames[] = {
            "Terrain Brush",
            "Mineral Patch (2x1)",
            "Vespene Geyser (4x2)",
            "Start Location (4x3)",
            "Terran Marine (Unit)",
            "Object Eraser"
        };
        for ( int i = 0; i < 6; ++i ) {
            bool sel = ( (int) ed.activeTool == i );
            if ( ImGui::Selectable( toolNames[i], sel ) ) {
                ed.activeTool = (EditorTool) i;
            }
        }

        ImGui::Separator();
        if ( ed.activeTool == Tool_Terrain ) {
            ImGui::TextUnformatted( "Terrain Type" );
            const TileTerrain terrains[5] = { Terrain_Grass, Terrain_Stone, Terrain_Dirt, Terrain_Metal, Terrain_Cliff };
            const ImVec4 swatches[5] = {
                { 0.25f, 0.48f, 0.22f, 1.0f },
                { 0.48f, 0.54f, 0.62f, 1.0f },
                { 0.52f, 0.42f, 0.28f, 1.0f },
                { 0.40f, 0.45f, 0.52f, 1.0f },
                { 0.26f, 0.24f, 0.28f, 1.0f },
            };
            for ( int i = 0; i < 5; ++i ) {
                ImGui::PushID( i );
                ImGui::ColorButton( "##sw", swatches[i], ImGuiColorEditFlags_NoTooltip, { 16, 16 } );
                ImGui::SameLine();
                if ( ImGui::RadioButton( terrain_name( terrains[i] ), ed.activeTerrain == terrains[i] ) ) {
                    ed.activeTerrain = terrains[i];
                }
                ImGui::PopID();
            }

            ImGui::Spacing();
            int brushSize = ed.brushRadius * 2 + 1;
            if ( ImGui::SliderInt( "Brush Radius", &ed.brushRadius, 0, 4 ) ) {
                brushSize = ed.brushRadius * 2 + 1;
            }
            ImGui::TextDisabled( "Footprint: %dx%d build tiles", brushSize, brushSize );
        } else if ( ed.activeTool == Tool_Mineral ) {
            ImGui::InputInt( "Mineral Amount", &ed.mineralAmount, 250, 500 );
            if ( ed.mineralAmount < 100 ) ed.mineralAmount = 100;
        } else if ( ed.activeTool == Tool_Geyser ) {
            ImGui::InputInt( "Gas Amount", &ed.geyserAmount, 250, 500 );
            if ( ed.geyserAmount < 100 ) ed.geyserAmount = 100;
        } else if ( ed.activeTool == Tool_StartLocation || ed.activeTool == Tool_Marine ) {
            ImGui::TextUnformatted( "Player Slot" );
            for ( uint8_t p = 0; p < MAX_PLAYERS; ++p ) {
                Color tc = team_color_primary( p );
                ImVec4 c = { tc.r / 255.0f, tc.g / 255.0f, tc.b / 255.0f, 1.0f };
                char label[32];
                snprintf( label, sizeof( label ), "Player %u", (unsigned) ( p + 1 ) );
                ImGui::PushID( p );
                ImGui::ColorButton( "##pcol", c, ImGuiColorEditFlags_NoTooltip, { 16, 16 } );
                ImGui::SameLine();
                if ( ImGui::RadioButton( label, ed.activeStartPlayer == p ) ) {
                    ed.activeStartPlayer = p;
                }
                ImGui::PopID();
            }
        }

        ImGui::Separator();
        ImGui::TextUnformatted( "Symmetry" );
        const char * symItems[] = { "None", "180 deg Rotational (2P)", "Mirror X (Left/Right)", "Mirror Y (Top/Bottom)" };
        int symIdx = (int) ed.symmetry;
        if ( ImGui::Combo( "##sym", &symIdx, symItems, 4 ) ) {
            ed.symmetry = (SymmetryMode) symIdx;
        }

        ImGui::Separator();
        ImGui::TextUnformatted( "Overlays" );
        ImGui::Checkbox( "Build Grid (G)", &ed.showBuildGrid );
        ImGui::Checkbox( "Walk Clearance (C)", &ed.showWalkClearance );
        ImGui::Checkbox( "Start Footprints", &ed.showStartFootprints );

        ImGui::Separator();
        ImGui::TextDisabled( "Controls:" );
        ImGui::TextWrapped( "LMB: Paint / Place\nRMB or MMB Drag: Pan\nWASD: Pan | Wheel: Zoom\nCtrl+Z / Ctrl+Y: Undo/Redo" );
    }
    ImGui::End();

    // 3. Right Panel: Map Properties & JSON Files
    ImGui::SetNextWindowPos( { (float) screenW - 270.0f, menuH }, ImGuiCond_Always );
    ImGui::SetNextWindowSize( { 270.0f, panelH }, ImGuiCond_Always );
    if ( ImGui::Begin( "Map Inspector", nullptr, sideFlags ) ) {
        ImGui::TextUnformatted( "Metadata" );
        if ( ImGui::InputText( "Name", ed.map.name, sizeof( ed.map.name ) ) ) {
            ed.dirty = true;
        }
        if ( ImGui::InputText( "Author", ed.map.author, sizeof( ed.map.author ) ) ) {
            ed.dirty = true;
        }
        if ( ImGui::InputText( "Tileset", ed.map.tileset, sizeof( ed.map.tileset ) ) ) {
            ed.dirty = true;
        }

        ImGui::Separator();
        uint32_t mapHash = map_asset_compute_hash( ed.map );
        ImGui::Text( "Size: %dx%d build (%dx%d walk)", ed.map.width, ed.map.height, MAP_WALK_W, MAP_WALK_H );
        ImGui::Text( "Starts: %u / %d", (unsigned) ed.map.startCount, MAX_PLAYERS );
        ImGui::Text( "Resources: %u / %d", (unsigned) ed.map.resourceCount, MAX_RESOURCES );
        ImGui::Text( "Units: %u / %d", (unsigned) ed.map.unitCount, MAX_MAP_UNITS );
        ImGui::Text( "Hash: 0x%08X", mapHash );

        std::string valErr;
        if ( map_asset_validate( ed.map, &valErr ) ) {
            ImGui::TextColored( { 0.35f, 0.92f, 0.45f, 1.0f }, "Validation: OK" );
        } else {
            ImGui::TextColored( { 0.95f, 0.35f, 0.35f, 1.0f }, "Invalid: %s", valErr.c_str() );
        }

        ImGui::Separator();
        ImGui::TextUnformatted( "Save JSON to assets/maps/" );
        ImGui::InputText( "##filename", ed.fileNameBuf, sizeof( ed.fileNameBuf ) );
        if ( ImGui::Button( "Save Map JSON", { -1.0f, 0.0f } ) ) {
            std::string fname = ed.fileNameBuf;
            if ( fname.empty() ) {
                fname = "untitled.json";
            }
            if ( fname.size() < 5 || fname.substr( fname.size() - 5 ) != ".json" ) {
                fname += ".json";
            }
            std::string fullPath = assets_path( ( "maps/" + fname ).c_str() );
            editor_save_map( ed, fullPath.c_str() );
        }

        ImGui::Separator();
        ImGui::TextUnformatted( "Maps in assets/maps/" );
        if ( ImGui::SmallButton( "Refresh" ) ) {
            editor_refresh_map_list( ed );
        }
        ImGui::BeginChild( "MapFileList", { 0.0f, 180.0f }, true );
        for ( const std::string & f : ed.mapFiles ) {
            if ( ImGui::Selectable( f.c_str() ) ) {
                std::string fullPath = assets_path( ( "maps/" + f ).c_str() );
                editor_load_map( ed, fullPath.c_str() );
            }
        }
        ImGui::EndChild();
    }
    ImGui::End();

    // 4. Bottom Status Bar
    ImGui::SetNextWindowPos( { 0.0f, (float) screenH - statusH }, ImGuiCond_Always );
    ImGui::SetNextWindowSize( { (float) screenW, statusH }, ImGuiCond_Always );
    ImGuiWindowFlags barFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings;
    if ( ImGui::Begin( "##StatusBar", nullptr, barFlags ) ) {
        if ( map_in_build_bounds( hoverBx, hoverBy ) ) {
            TileTerrain t = ed.map.terrain[map_build_idx( hoverBx, hoverBy )];
            uint8_t cl = ed.previewSimMap.walkClearance[map_walk_idx( hoverBx * 2, hoverBy * 2 )];
            ImGui::Text( "Tile (%d, %d) | %s | Clearance: %u | Zoom: %.0f%%",
                         hoverBx, hoverBy, terrain_name( t ), (unsigned) cl, ed.cam.zoom * 100.0f );
        } else {
            ImGui::Text( "Outside map | Zoom: %.0f%%", ed.cam.zoom * 100.0f );
        }

        if ( ed.statusTimer > 0.0f && !ed.statusText.empty() ) {
            ImGui::SameLine( (float) screenW * 0.45f );
            ImGui::TextColored( { 0.95f, 0.85f, 0.35f, 1.0f }, "%s", ed.statusText.c_str() );
        }
    }
    ImGui::End();
}
