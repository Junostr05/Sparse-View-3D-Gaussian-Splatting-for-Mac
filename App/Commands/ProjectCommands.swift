import SwiftUI

/// The actions of the frontmost project window, published with `focusedSceneValue(\.projectActions, …)`. Each action
/// carries whether it can run now, so the Project menu enables exactly what the window's buttons enable.
struct ProjectActions {
    var canEstimatePoses: Bool
    var estimatePoses: () -> Void
    var canGeneratePointCloud: Bool
    var generatePointCloud: () -> Void
    var canTrain: Bool
    var train: () -> Void
    var canStop: Bool
    var stop: () -> Void
}

private struct ProjectActionsKey: FocusedValueKey {
    typealias Value = ProjectActions
}

extension FocusedValues {
    var projectActions: ProjectActions? {
        get { self[ProjectActionsKey.self] }
        set { self[ProjectActionsKey.self] = newValue }
    }
}

/// The Project menu: the workflow steps in order, with shortcuts, for the frontmost project window. Every action of the
/// Workflow tab is reachable from the menu bar and the keyboard.
struct ProjectCommands: Commands {
    @FocusedValue(\.projectActions) private var actions: ProjectActions?

    var body: some Commands {
        CommandMenu("Project") {
            Button("Estimate Poses") {
                actions?.estimatePoses()
            }
            .keyboardShortcut("e", modifiers: [.command, .shift])
            .disabled(!(actions?.canEstimatePoses ?? false))
            Button("Generate Point Cloud") {
                actions?.generatePointCloud()
            }
            .keyboardShortcut("p", modifiers: [.command, .shift])
            .disabled(!(actions?.canGeneratePointCloud ?? false))
            Button("Train Gaussian Splat") {
                actions?.train()
            }
            .keyboardShortcut("t", modifiers: [.command, .shift])
            .disabled(!(actions?.canTrain ?? false))
            Divider()
            Button("Stop") {
                actions?.stop()
            }
            .keyboardShortcut(".", modifiers: .command)
            .disabled(!(actions?.canStop ?? false))
        }
    }
}

/// Reloads the library from its folder; published by the library window while it is focused.
struct ReloadLibraryAction {
    let perform: () -> Void
}

private struct ReloadLibraryKey: FocusedValueKey {
    typealias Value = ReloadLibraryAction
}

extension FocusedValues {
    var reloadLibrary: ReloadLibraryAction? {
        get { self[ReloadLibraryKey.self] }
        set { self[ReloadLibraryKey.self] = newValue }
    }
}
