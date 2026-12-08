import SwiftUI
import SplatCore
import SplatIO

/// The window of a `.gsproj` project: image list, live viewport and the training inspector.
struct ProjectWindow: View {
    let document: Binding<ProjectDocument>
    /// The package name without extension, used as the default export name.
    let name: String
    /// The package folder on disk, where autosaves are written. Nil for a document that is not saved yet.
    let packageURL: URL?
    /// The app's training queue, used by the command palette.
    let queue: TrainingQueue
    @State private var model = ProjectModel()
    @State private var pipeline = PipelineModel()
    @State private var isInspectorPresented = true
    /// True while a drag hovers over the window.
    @State private var isDropTargeted = false
    /// A drop that replaces the current capture, waiting for the user's confirmation.
    @State private var pendingDrop: DropAction?
    /// The next-step hint over the viewport was closed for this window.
    @State private var isNextStepDismissed = false

    var body: some View {
        let contents: ProjectContents = document.wrappedValue.contents
        NavigationSplitView {
            ProjectImageSidebar(contents: contents, viewer: model.viewer)
                .navigationSplitViewColumnWidth(min: 200, ideal: 250)
        } detail: {
            detail(for: contents)
                .overlay(alignment: .top) {
                    if let activity = ProjectActivity.current(model: model, pipeline: pipeline) {
                        ActivityCapsule(activity: activity)
                            .padding(.top, 12)
                    } else if model.viewer != nil, !isNextStepDismissed,
                              NextStepCapsule.applies(contents: contents, model: model, pipeline: pipeline) {
                        NextStepCapsule(contents: contents, model: model, actions: projectActions(for: contents)) {
                            isNextStepDismissed = true
                        }
                        .padding(.top, 12)
                    }
                }
                .animation(.default, value: ProjectActivity.current(model: model, pipeline: pipeline)?.title)
                // On the detail column, so the items sit over the viewport and never crowd into the sidebar's title bar.
                .toolbar {
                    if let viewer = model.viewer {
                        ToolbarItemGroup(placement: .primaryAction) {
                            EditModeToggle(model: viewer)
                            CleanUpButton(model: viewer)
                            ExportButton(model: viewer, defaultName: name, onFailure: { model.errorMessage = $0 })
                        }
                    }
                    ToolbarSpacer(.fixed, placement: .primaryAction)
                    ToolbarItem(placement: .primaryAction) {
                        Toggle(isOn: $isInspectorPresented) {
                            Label("Inspector", systemImage: "sidebar.trailing")
                        }
                        .help(isInspectorPresented ? "Hide the inspector" : "Show the inspector")
                    }
                }
        }
        // The running step or the step the project is at, as the window subtitle: no toolbar space taken.
        .navigationSubtitle(statusSubtitle(for: contents))
        // Below this the viewport gets too narrow to read next to the sidebar and the inspector.
        .frame(minWidth: 1000, minHeight: 620)
        .inspector(isPresented: $isInspectorPresented) {
            ProjectInspector(document: document, model: model, pipeline: pipeline)
                .inspectorColumnWidth(min: 240, ideal: 300, max: 380)
        }
        .task {
            model.packageURL = packageURL
            await model.checkForRecovery(contents: contents)
            await model.restoreCheckpoint(contents, document: document)
            // No checkpoint: show the cameras and points of the pose step, if any.
            model.showPosesPreview(document.wrappedValue.contents, document: document)
        }
        .onChange(of: contents.manifest.imageFiles) { _, _ in
            // New poses were just adopted: show them at once.
            model.showPosesPreview(document.wrappedValue.contents, document: document)
        }
        .safeAreaInset(edge: .top) {
            RecoveryBanner(model: model, document: document)
        }
        .onDisappear {
            pipeline.close()
            if let url = packageURL {
                ActiveProjectTraining.set(url, training: false)
            }
        }
        .onChange(of: model.isTraining, initial: false) { (_, training: Bool) in
            // The training queue skips a project while its window trains it.
            if let url = packageURL {
                ActiveProjectTraining.set(url, training: training)
            }
        }
        .focusedSceneValue(\.projectActions, projectActions(for: contents))
        .commandPalette { openWindow in
            CommandRegistry.projectWindowCommands(viewer: model.viewer, project: model, document: document,
                                                  openWindow: openWindow, queue: queue, projectURL: packageURL)
        }
        .dropDestination(for: URL.self) { urls, _ in
            handleDrop(urls)
            return true
        } isTargeted: { isDropTargeted = $0 }
        .overlay {
            if isDropTargeted {
                ProjectDropHighlight()
            }
        }
        .alert("Replace the current capture?", isPresented: isConfirmingReplace) {
            Button("Replace", role: .destructive) {
                if let action = pendingDrop {
                    pendingDrop = nil
                    ProjectDropRouter.perform(action, replacing: true, document: document, model: model, pipeline: pipeline)
                }
            }
            Button("Cancel", role: .cancel) {
                pendingDrop = nil
            }
        } message: {
            Text("The images, poses and trained models in this project are replaced by the dropped items. Training settings stay.")
        }
    }

    private func statusSubtitle(for contents: ProjectContents) -> String {
        if let activity = ProjectActivity.current(model: model, pipeline: pipeline) {
            return "\(activity.title): \(activity.detail)"
        }
        return ProjectActivity.stage(contents: contents, model: model, pipeline: pipeline)
    }

    /// What the Project menu can do in this window, matching the Workflow tab's buttons.
    private func projectActions(for contents: ProjectContents) -> ProjectActions {
        let hasImages: Bool = !contents.manifest.imageFiles.isEmpty
        let busy: Bool = model.isTraining || model.isBuildingCloud || pipeline.isEstimating
        return ProjectActions(
            canEstimatePoses: !hasImages && pipeline.canEstimatePoses,
            estimatePoses: { pipeline.estimatePoses(document: document, project: model) },
            canGeneratePointCloud: hasImages && !busy,
            generatePointCloud: { model.showDenseCloud(document: document) },
            canTrain: hasImages && !busy,
            train: {
                if model.canContinue(document.wrappedValue.contents) {
                    model.continueTraining(document: document)
                } else {
                    model.startTraining(document: document)
                }
            },
            canStop: busy,
            stop: {
                if pipeline.isEstimating {
                    pipeline.cancelEstimation()
                } else if model.isBuildingCloud {
                    model.cancelPointCloud()
                } else if model.isTraining {
                    model.stop()
                }
            })
    }

    private var isConfirmingReplace: Binding<Bool> {
        Binding(get: { pendingDrop != nil },
                set: { isPresented in
                    if !isPresented {
                        pendingDrop = nil
                    }
                })
    }

    /// Classifies a drop. An empty project imports at once; a project with images asks before it is replaced.
    private func handleDrop(_ urls: [URL]) {
        let action: DropAction = ProjectDropRouter.classify(urls)
        let decision: ProjectDropRouter.Decision = ProjectDropRouter.decide(
            action,
            hasCapture: !document.wrappedValue.contents.manifest.imageFiles.isEmpty,
            isTraining: model.isTraining
        )
        switch decision {
        case .perform(let performed):
            ProjectDropRouter.perform(performed, replacing: false, document: document, model: model, pipeline: pipeline)
        case .confirmReplace(let pending):
            pendingDrop = pending
        case .refuse(let message):
            model.errorMessage = message
        }
    }

    /// The viewport is content (no glass). Until a model exists, the guided card names the current step, and the
    /// frame strip of pending frames sits below it.
    @ViewBuilder
    private func detail(for contents: ProjectContents) -> some View {
        if let viewer = model.viewer {
            ViewerContent(model: viewer)
        } else if contents.manifest.imageFiles.isEmpty && pipeline.hasCandidates {
            VStack(spacing: 0) {
                GuidedStartView(document: document, model: model, pipeline: pipeline)
                    .frame(maxHeight: 340)
                Divider()
                FrameStripView(pipeline: pipeline)
            }
        } else {
            GuidedStartView(document: document, model: model, pipeline: pipeline)
        }
    }
}
