import Metal
import Observation
import SwiftUI
import SplatCore
import SplatDepth
import SplatIO
import SplatTraining

/// Updated package contents plus an optional, non-fatal message for the inspector.
nonisolated struct ImportResult: Sendable {
    let contents: ProjectContents
    let message: String?
}

/// Blocking file, decode and GPU-budget work. Each function runs off the main actor (`@concurrent`).
nonisolated enum ProjectImport {
    /// Reads `sparse/0` and `images/` from a COLMAP folder and returns the updated package contents.
    @concurrent
    static func colmapContents(folder: URL, base: ProjectContents) async throws -> ProjectContents {
        try withSecurityScope(folder) { () throws -> ProjectContents in
            let sparse: URL = folder.appending(path: "sparse/0", directoryHint: .isDirectory)
            let cameras: Data = try Data(contentsOf: sparse.appending(path: "cameras.bin"))
            let images: Data = try Data(contentsOf: sparse.appending(path: "images.bin"))
            let points: Data? = try? Data(contentsOf: sparse.appending(path: "points3D.bin"))

            let records = try COLMAPReader.readImages(images)
            let imageRoot: URL = folder.appending(path: "images", directoryHint: .isDirectory)
            var imageFiles: [String: Data] = [:]
            var missing: [String] = []
            for record in records {
                if let data = try? Data(contentsOf: imageRoot.appending(path: record.name)) {
                    imageFiles[record.name] = data
                } else {
                    missing.append(record.name)
                }
            }
            guard missing.isEmpty else {
                throw DatasetError.missingImages(missing)
            }
            return ProjectBundle.importCOLMAP(cameras: cameras,
                                              images: images,
                                              points3D: points,
                                              imageFiles: imageFiles,
                                              into: base)
        }
    }

    /// Reads `capture.json`, the images it names and each frame's depth file, if it lists one.
    /// Missing or unreadable depth files do not fail the import; they are named in the message.
    @concurrent
    static func arkitContents(folder: URL, base: ProjectContents) async throws -> ImportResult {
        try withSecurityScope(folder) { () throws -> ImportResult in
            let captureData: Data = try Data(contentsOf: folder.appending(path: "capture.json"))
            let capture: ARKitCapture
            do {
                capture = try JSONDecoder().decode(ARKitCapture.self, from: captureData)
            } catch {
                throw DatasetError.invalidARKitCapture(String(describing: error))
            }
            var imageFiles: [String: Data] = [:]
            var missing: [String] = []
            for frame in capture.frames {
                if let data = try? Data(contentsOf: folder.appending(path: frame.image)) {
                    imageFiles[frame.image] = data
                } else {
                    missing.append(frame.image)
                }
            }
            guard missing.isEmpty else {
                throw DatasetError.missingImages(missing)
            }

            var depthFiles: [String: Data] = [:]
            var missingDepth: [String] = []
            var unreadableDepth: [String] = []
            for frame in capture.frames {
                guard let depthName = frame.depth else {
                    continue
                }
                guard let data = try? Data(contentsOf: folder.appending(path: depthName)) else {
                    missingDepth.append(frame.image)
                    continue
                }
                do {
                    _ = try DepthMapCodec.decode(data)
                    depthFiles[frame.image] = data
                } catch {
                    unreadableDepth.append(frame.image)
                }
            }

            let contents: ProjectContents = ProjectBundle.importARKit(capture: captureData,
                                                                      imageFiles: imageFiles,
                                                                      depthFiles: depthFiles,
                                                                      into: base)
            return ImportResult(contents: contents,
                                message: depthMessage(missing: missingDepth, unreadable: unreadableDepth))
        }
    }

    /// Reads every `<image name>.sdpt` in a folder and stores the ones that match an image. Files that match
    /// no image, or do not decode, are named in the message.
    @concurrent
    static func depthContents(folder: URL, base: ProjectContents) async throws -> ImportResult {
        try withSecurityScope(folder) { () throws -> ImportResult in
            let names: Set<String> = Set(base.manifest.imageFiles)
            let suffix: String = "." + DepthMapCodec.fileExtension
            let entries: [URL] = try FileManager.default.contentsOfDirectory(at: folder,
                                                                            includingPropertiesForKeys: nil)
            var maps: [String: DepthMap] = [:]
            var unmatched: [String] = []
            var unreadable: [String] = []
            for entry in entries where entry.lastPathComponent.hasSuffix(suffix) {
                let fileName: String = entry.lastPathComponent
                let imageName: String = String(fileName.dropLast(suffix.count))
                guard names.contains(imageName) else {
                    unmatched.append(fileName)
                    continue
                }
                do {
                    maps[imageName] = try DepthMapCodec.decode(Data(contentsOf: entry))
                } catch {
                    unreadable.append(fileName)
                }
            }

            let contents: ProjectContents = maps.isEmpty ? base : ProjectBundle.withDepthMaps(base, maps)
            var parts: [String] = []
            if maps.count + unmatched.count + unreadable.count == 0 {
                parts.append("No .sdpt depth maps were found in the folder.")
            } else {
                parts.append("Imported \(maps.count) depth map\(maps.count == 1 ? "" : "s").")
            }
            if !unmatched.isEmpty {
                parts.append("No image matches: \(Self.listing(unmatched)).")
            }
            if !unreadable.isEmpty {
                parts.append("Could not be read: \(Self.listing(unreadable)).")
            }
            return ImportResult(contents: contents, message: parts.joined(separator: " "))
        }
    }

    /// Summary of the depth files an ARKit import could not use. `nil` when every listed file was found.
    static func depthMessage(missing: [String], unreadable: [String]) -> String? {
        var parts: [String] = []
        if !missing.isEmpty {
            parts.append("Depth files are missing for \(listing(missing)).")
        }
        if !unreadable.isEmpty {
            parts.append("Depth files could not be read for \(listing(unreadable)).")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " ")
    }

    /// Up to five names, then the count of the rest.
    static func listing(_ names: [String]) -> String {
        let shown: String = names.prefix(5).joined(separator: ", ")
        let rest: Int = names.count - min(names.count, 5)
        return rest > 0 ? "\(shown) and \(rest) more" : shown
    }

    /// Parses the stored checkpoint PLY, if the package has one.
    @concurrent
    static func loadCheckpoint(_ contents: ProjectContents) async throws -> GaussianCloud? {
        try ProjectBundle.latestCheckpoint(contents)
    }

    /// The autosave manifest in the package folder, or nil when the package has no autosave.
    @concurrent
    static func autosaveManifest(_ packageURL: URL) async throws -> AutosaveManifest? {
        try AutosaveStore.manifest(packageURL: packageURL)
    }

    /// The complete autosave of the package folder, read and checked, or nil when there is none.
    @concurrent
    static func loadAutosave(_ packageURL: URL) async throws -> AutosaveSnapshot? {
        try AutosaveStore.read(packageURL: packageURL)
    }

    /// Deletes the autosave files of the package folder.
    @concurrent
    static func removeAutosave(_ packageURL: URL) async throws {
        try AutosaveStore.remove(packageURL: packageURL)
    }

    /// The cloud a continuation starts from. Shared with the headless runner (`HeadlessTraining.continuationStart`).
    @concurrent
    static func continuationStart(_ contents: ProjectContents) async throws -> GaussianCloud {
        try HeadlessTraining.continuationStart(contents)
    }

    /// Runs `body` inside the folder's security-scoped access, when the system grants one.
    static func withSecurityScope<T>(_ folder: URL, _ body: () throws -> T) rethrows -> T {
        let scoped: Bool = folder.startAccessingSecurityScopedResource()
        defer {
            if scoped {
                folder.stopAccessingSecurityScopedResource()
            }
        }
        return try body()
    }
}

/// State and actions of the project window: import, training and checkpoints.
@Observable
final class ProjectModel {
    /// Latest progress without its preview. `nil` before the first run.
    private(set) var progress: TrainingProgress?
    private(set) var isTraining = false
    /// Options of "Continue Training". Edited in the inspector while no run is active.
    var continuation = ContinuationSettings()
    /// True while a continuation of a stored model runs (as opposed to a run from scratch).
    private(set) var isContinuing = false
    /// Iterations of the stored model plus all completed rounds of the current continuation.
    private(set) var totalIterations = 0
    /// 1-based number of the round in progress, 0 when no continuation runs.
    private(set) var round = 0
    /// Recorded progress of the current run, for the training dashboard. Reset by a new run and by an import.
    private(set) var history = TrainingHistory()
    /// True while the current run has no iteration target (an endless continuation).
    private(set) var isEndlessRun = false
    /// Memory the default Metal device has allocated, in bytes. Refreshed with each progress event.
    private(set) var gpuMemoryBytes: Int = 0
    var errorMessage: String?
    /// Non-fatal notes from the last import or run, such as depth files that were missing or unreadable.
    var warningMessage: String?
    /// Depth outcome per image from the last preparation. `nil` until a run has prepared depth.
    private(set) var depthStatuses: [DepthStatusRow]?
    /// Which depth estimator the last preparation used, for example "Depth: Depth Anything 3, bundled (automatic)".
    private(set) var depthEstimatorNote: String?
    /// The viewport model. Created from the stored checkpoint, or from the initial cloud of a run.
    private(set) var viewer: ViewerModel?
    /// `true` while the dense cloud preview computes its depth and cloud. Nothing else runs then.
    private(set) var isBuildingCloud: Bool = false
    /// Number of points of the last generated point cloud, shown in the Point Cloud section.
    private(set) var pointCloudSummary: String?
    /// What the point cloud generation is doing right now ("Depth: view 12 of 188"), with the elapsed time.
    private(set) var pointCloudStatus: String?
    @ObservationIgnored private var pointCloudTask: Task<Void, Never>?
    /// The latest depth map computed while depth runs (point cloud or training), until the next one replaces it.
    private(set) var depthPreview: DepthPreviewImage?

    /// An autosave of an interrupted run that is newer than the latest checkpoint. Offered by the recovery banner.
    private(set) var pendingRecovery: AutosaveManifest?
    /// The package folder of the open project. Autosaves are written into its `checkpoints/` folder. Nil when unsaved.
    @ObservationIgnored var packageURL: URL?
    /// Writes the autosaves of the session in progress.
    @ObservationIgnored private var autosaveWriter: AutosaveWriter?

    @ObservationIgnored private var session: TrainingSession?
    /// The task running the current session. Its value is the session's outcome, nil when the run threw.
    @ObservationIgnored private var runTask: Task<TrainingOutcome?, Never>?
    /// The held-out view of the current leave-one-out run. Named only in the `.selection` phase, so the
    /// final-phase events and the checkpoint take it from here.
    @ObservationIgnored private var heldOutViewName: String?
    /// True while the viewer's base cloud is the stored latest checkpoint, so its edits can be saved.
    /// False while a training preview is the base: a preview is not stored, and its deletions would
    /// refer to a cloud the package does not hold.
    @ObservationIgnored private var editsTargetCheckpoint = false
    /// Iterations already trained before the current session's round: the stored checkpoint's count, plus
    /// the rounds that finished. Zero for a run from scratch. Checkpoint records and progress are cumulative.
    @ObservationIgnored private var iterationOffset = 0
    /// Set by `stop()`. Ends an endless continuation between rounds, when no session is running to cancel.
    @ObservationIgnored private var stopRequested = false
    /// The default Metal device, read for its allocated memory. Created once, not per progress event.
    @ObservationIgnored private static let metalDevice: MTLDevice? = MTLCreateSystemDefaultDevice()

    var isPaused: Bool {
        progress?.state == .paused
    }

    /// Cumulative iteration target of the current run: stored iterations plus the run's total. `nil` without
    /// progress, and for an endless continuation.
    var runTotalIterations: Int? {
        guard let progress, !isEndlessRun else {
            return nil
        }
        return iterationOffset + progress.totalIterations
    }

    // MARK: - Import

    func importCOLMAP(folder: URL, into document: Binding<ProjectDocument>) {
        guard !isTraining else { return }
        let base: ProjectContents = document.wrappedValue.contents
        Task {
            do {
                let updated = try await ProjectImport.colmapContents(folder: folder, base: base)
                self.adopt(updated, into: document)
            } catch {
                self.errorMessage = Self.describe(error)
            }
        }
    }

    func importARKit(folder: URL, into document: Binding<ProjectDocument>) {
        guard !isTraining else { return }
        let base: ProjectContents = document.wrappedValue.contents
        Task {
            do {
                let updated: ImportResult = try await ProjectImport.arkitContents(folder: folder, base: base)
                self.adopt(updated.contents, into: document)
                self.warningMessage = updated.message
            } catch {
                self.errorMessage = Self.describe(error)
            }
        }
    }

    /// Stores the `.sdpt` depth maps of a folder whose names match the images of the project.
    func importDepthMaps(folder: URL, into document: Binding<ProjectDocument>) {
        guard !isTraining else { return }
        let base: ProjectContents = document.wrappedValue.contents
        Task {
            do {
                let updated: ImportResult = try await ProjectImport.depthContents(folder: folder, base: base)
                // The viewer and the progress stay: depth maps do not change the reconstruction shown.
                document.wrappedValue.contents = updated.contents
                self.errorMessage = nil
                self.warningMessage = updated.message
            } catch {
                self.errorMessage = Self.describe(error)
            }
        }
    }

    /// Replaces the package contents after an import. Any viewer of the old model is dropped.
    func adopt(_ contents: ProjectContents, into document: Binding<ProjectDocument>) {
        document.wrappedValue.contents = contents
        viewer = nil
        progress = nil
        history.reset()
        errorMessage = nil
        warningMessage = nil
        depthStatuses = nil
        depthEstimatorNote = nil
    }

    // MARK: - Viewer

    /// Shows the stored checkpoint in the viewport, if the package has one and no viewer exists yet.
    /// The stored deletions of that checkpoint are applied, and later edits are written into `document`.
    func restoreCheckpoint(_ contents: ProjectContents, document: Binding<ProjectDocument>) async {
        guard viewer == nil, !isTraining else { return }
        do {
            guard let cloud = try await ProjectImport.loadCheckpoint(contents) else { return }
            guard viewer == nil else { return }
            let restored: ViewerModel = makeViewer(cloud: cloud, contents: contents,
                                                   document: document, baseIsCheckpoint: true)
            do {
                // The deletions belong to the latest checkpoint only: a different count means they are stale.
                if let stored = try ProjectBundle.deletions(contents), stored.baseGaussianCount == cloud.count {
                    restored.restoreDeletions(stored.deleted)
                }
            } catch {
                warningMessage = "The stored edits could not be read and were not applied: \(Self.describe(error))"
            }
            viewer = restored
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    /// Shows the cameras and the sparse points the pose step produced, as points, as soon as the project has poses and
    /// nothing else to show. Nothing is trained or computed: the points come from the project (points3D.bin).
    func showPosesPreview(_ contents: ProjectContents, document: Binding<ProjectDocument>) {
        guard viewer == nil, !isTraining, !isBuildingCloud,
              let data = contents.files[ProjectLayout.colmapDirectory + "/points3D.bin"],
              let points = try? COLMAPReader.readPoints3D(data), !points.isEmpty else {
            return
        }
        var positions: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        positions.reserveCapacity(points.count)
        colors.reserveCapacity(points.count)
        for point in points {
            positions.append(SIMD3<Float>(Float(point.position.x), Float(point.position.y), Float(point.position.z)))
            colors.append(SIMD3<Float>(Float(point.color.x) / 255, Float(point.color.y) / 255, Float(point.color.z) / 255))
        }
        let configuration: TrainingConfiguration = contents.manifest.training
        let cloud: GaussianCloud = GaussianInitializer.fromPoints(
            PointCloud(positions: positions, colors: colors),
            shDegree: configuration.shDegree, initialOpacity: configuration.initialOpacity,
            maxCount: 500_000, seed: configuration.seed)
        let shown: ViewerModel = makeViewer(cloud: cloud, contents: contents, document: document, baseIsCheckpoint: false)
        shown.displayMode = .points
        shown.pointSize = Self.pointSize(forCount: cloud.count)
        viewer = shown
    }

    /// Creates the viewport model for `cloud`. Its deletions are written into `document` through
    /// `ProjectBundle.withDeletions`, but only while the base cloud is the stored checkpoint.
    private func makeViewer(cloud: GaussianCloud,
                            contents: ProjectContents,
                            document: Binding<ProjectDocument>,
                            baseIsCheckpoint: Bool) -> ViewerModel {
        editsTargetCheckpoint = baseIsCheckpoint
        // The scene transform and crop are view settings of the project: stored beside the deletions, never read by
        // training, and kept when a checkpoint is written.
        let storedTransform: SceneTransform? = try? ProjectBundle.sceneTransform(contents)
        let storedCrop: CropBox? = try? ProjectBundle.cropBox(contents)
        let model = ViewerModel(scene: LoadedScene(cloud: cloud, removedNonFinite: 0),
                                upAxis: UpAxis.forProject(contents.manifest),
                                cameras: (try? ProjectBundle.cameraPoses(contents, useRefinedPoses: true)) ?? [],
                                sceneTransform: storedTransform ?? .identity,
                                crop: storedCrop)
        // Editing is locked while a run is in progress; `runTraining` unlocks it at the end.
        model.isEditingAllowed = !isTraining
        model.onDeletionsChanged = { [weak self] baseCount, deleted in
            guard self?.editsTargetCheckpoint == true else { return }
            document.wrappedValue.contents = ProjectBundle.withDeletions(document.wrappedValue.contents,
                                                                         baseGaussianCount: baseCount,
                                                                         deleted: deleted)
        }
        model.onSceneEditsChanged = { transform, box in
            var updated: ProjectContents = document.wrappedValue.contents
            do {
                updated = try ProjectBundle.withSceneTransform(updated, transform)
                updated = try ProjectBundle.withCropBox(updated, box)
            } catch {
                return
            }
            document.wrappedValue.contents = updated
        }
        return model
    }

    // MARK: - Training

    func startTraining(document: Binding<ProjectDocument>) {
        guard !isTraining else { return }
        guard !document.wrappedValue.contents.manifest.imageFiles.isEmpty else {
            errorMessage = "Import a capture before training."
            return
        }
        // A run from scratch trains on the original poses, so the refined poses of earlier runs are dropped.
        document.wrappedValue.contents = ProjectBundle.withoutRefinedPoses(document.wrappedValue.contents)
        let contents: ProjectContents = document.wrappedValue.contents
        errorMessage = nil
        progress = nil
        history.reset()
        isEndlessRun = false
        heldOutViewName = nil
        iterationOffset = 0
        totalIterations = 0
        round = 0
        isContinuing = false
        stopRequested = false
        isTraining = true
        viewer?.isEditingAllowed = false
        Task {
            await self.runTraining(contents: contents, document: document)
        }
    }

    /// True when the project has images and a stored checkpoint to continue from, and no run is active.
    func canContinue(_ contents: ProjectContents) -> Bool {
        !isTraining
            && !contents.manifest.imageFiles.isEmpty
            && contents.files[ProjectLayout.latestCheckpoint] != nil
    }

    /// Continues optimizing the stored checkpoint: rounds of `continuation.roundIterations` each, repeated
    /// until Stop when `continuation.isEndless` is set. Every round saves its result as the checkpoint.
    func continueTraining(document: Binding<ProjectDocument>) {
        let contents: ProjectContents = document.wrappedValue.contents
        guard !isTraining, canContinue(contents) else { return }
        errorMessage = nil
        progress = nil
        history.reset()
        isEndlessRun = continuation.isEndless
        heldOutViewName = nil
        iterationOffset = 0
        totalIterations = 0
        round = 0
        isContinuing = true
        stopRequested = false
        isTraining = true
        viewer?.isEditingAllowed = false
        Task {
            await self.runContinuation(contents: contents, document: document)
        }
    }

    private func runTraining(contents: ProjectContents, document: Binding<ProjectDocument>) async {
        do {
            // A run from scratch starts from the original poses.
            let depth: DepthPreparedRun = try await prepareDepth(contents: contents, document: document,
                                                                 useRefinedPoses: false)
            if viewer == nil {
                let cloud: GaussianCloud = await DepthPipeline.previewCloud(depth)
                if viewer == nil {
                    viewer = makeViewer(cloud: cloud, contents: contents, document: document, baseIsCheckpoint: false)
                }
            }
            // Each run builds its own initial cloud from its own dataset (see `DepthPreparedRun.initializer`).
            let trainingSession = TrainingSession(dataset: depth.dataset,
                                                  configuration: depth.configuration,
                                                  initializer: depth.initializer,
                                                  autosave: makeAutosaveHandler(offset: 0))
            _ = await consume(trainingSession, viewNames: depth.dataset.views.map(\.name), document: document)
        } catch {
            errorMessage = Self.describe(error)
        }
        session = nil
        runTask = nil
        isTraining = false
        viewer?.isEditingAllowed = true
    }

    /// Continuation: loads the stored checkpoint (minus its deletions), then trains rounds from it. Each round
    /// is a new session that starts from the cloud the previous round stored. Endless mode repeats rounds
    /// while the last one finished and no stop was requested.
    private func runContinuation(contents: ProjectContents, document: Binding<ProjectDocument>) async {
        do {
            var cloud: GaussianCloud = try await ProjectImport.continuationStart(contents)
            // Exact resume (v1.5): the stored optimizer state continues the Adam moments. A state that does not read is
            // skipped with a warning; the rounds then start with fresh Adam state, as before.
            var carried: OptimizerState?
            do {
                carried = try ProjectBundle.optimizerState(contents)
            } catch {
                warningMessage = "The stored optimizer state could not be read, so Adam starts fresh."
            }
            // Depth is prepared once for all rounds, as in `runTraining`. The continuation starts from the refined poses,
            // so its rounds refine them further and its checkpoint matches them.
            let depth: DepthPreparedRun = try await prepareDepth(contents: contents, document: document,
                                                                 useRefinedPoses: true)
            iterationOffset = contents.manifest.checkpoints.last?.iteration ?? 0
            totalIterations = iterationOffset
            round = 0
            while true {
                round += 1
                // Each round takes its own copy of the settings, so edits in the inspector apply from the next round.
                let settings: ContinuationSettings = continuation
                let roundConfiguration: TrainingConfiguration = depth.configuration.continued(
                    from: cloud.count,
                    shDegree: cloud.shDegree,
                    round: round - 1,
                    settings: settings
                )
                let roundSession = TrainingSession(dataset: depth.dataset,
                                                   initialCloud: cloud,
                                                   configuration: roundConfiguration,
                                                   optimizerState: carried,
                                                   autosave: makeAutosaveHandler(offset: iterationOffset))
                // `consume` has already stored this round's checkpoint and refined poses when it returns.
                let result = await consume(roundSession, viewNames: depth.dataset.views.map(\.name), document: document)
                guard let terminal = result.terminal,
                      terminal.state == .finished,
                      let finalCloud = terminal.preview else {
                    break
                }
                // The next round continues the moments this round ended with.
                carried = result.outcome?.optimizerState
                iterationOffset += terminal.iteration
                totalIterations = iterationOffset
                cloud = finalCloud
                guard continuation.isEndless, !stopRequested, !Task.isCancelled else {
                    break
                }
            }
        } catch {
            errorMessage = Self.describe(error)
        }
        session = nil
        runTask = nil
        isTraining = false
        isContinuing = false
        round = 0
        viewer?.isEditingAllowed = true
    }

    /// Depth preparation shared by a run and a continuation. Depth problems never fail it: they only appear in
    /// the status and the warning. Maps the monocular model produced are cached in the project.
    /// Builds the dense cloud from the depth of every view, the cloud training starts from, and shows it as points in
    /// the viewport. Nothing is trained and the saved model is not changed.
    func showDenseCloud(document: Binding<ProjectDocument>) {
        guard !isTraining, !isBuildingCloud else {
            return
        }
        let contents: ProjectContents = document.wrappedValue.contents
        guard !contents.manifest.imageFiles.isEmpty else {
            errorMessage = "Import a capture before showing the dense cloud."
            return
        }
        errorMessage = nil
        pointCloudSummary = nil
        pointCloudStatus = "Starting\u{2026}"
        isBuildingCloud = true
        pointCloudTask = Task {
            await self.runDenseCloudPreview(contents: contents, document: document)
        }
    }

    /// Radius in pixels for a point cloud of `count` points: sparse clouds get larger points so they stay visible, dense
    /// ones smaller points so they read as a surface. The slider in the display controls changes it afterwards.
    static func pointSize(forCount count: Int) -> Double {
        switch count {
        case ..<30_000: 6
        case ..<100_000: 5
        case ..<400_000: 4
        default: 3
        }
    }

    /// Most points of the point cloud preview. The memory budget may lower it.
    static let previewPointLimit: Int = 1_000_000

    /// Stops the point cloud generation. Nothing is shown and nothing changes in the project.
    func cancelPointCloud() {
        pointCloudTask?.cancel()
    }

    private func runDenseCloudPreview(contents: ProjectContents, document: Binding<ProjectDocument>) async {
        let start: Date = Date()
        let report: @Sendable (String) -> Void = { text in
            Task { @MainActor in
                guard self.isBuildingCloud else {
                    return
                }
                let seconds: Int = Int(Date().timeIntervalSince(start))
                self.pointCloudStatus = "\(text) (\(seconds / 60):\(String(format: "%02d", seconds % 60)))"
            }
        }
        defer {
            pointCloudStatus = nil
            pointCloudTask = nil
        }
        do {
            // The preview is for looking at, not for starting a training, so it may hold many more points than the
            // training's initial cloud. Only this copy changes; the project's settings stay.
            var preview: ProjectContents = contents
            preview.manifest.training.denseInit.maxPoints = Self.previewPointLimit
            let depth: DepthPreparedRun = try await prepareDepth(contents: preview, document: document,
                                                                 useRefinedPoses: false, progress: report)
            try Task.checkCancellation()
            // Without any depth the "cloud" would be the pose points again: say so instead of showing it as new.
            let hasDepth: Bool = depth.report.views.contains { $0 != .none }
            guard hasDepth else {
                let reason: String = depth.warnings.first ?? "No depth model is available."
                errorMessage = "No new point cloud was built. \(reason) Install it in Settings \u{203A} Models, "
                    + "or choose LingBot-Map as the source of the point cloud."
                isBuildingCloud = false
                return
            }
            report("Building the point cloud\u{2026}")
            let cloud: GaussianCloud = await DepthPipeline.previewCloud(depth)
            try Task.checkCancellation()
            let shown: ViewerModel = makeViewer(cloud: cloud, contents: contents, document: document,
                                                baseIsCheckpoint: false)
            shown.displayMode = .points
            shown.pointSize = Self.pointSize(forCount: cloud.count)
            viewer = shown
            pointCloudSummary = "\(cloud.count.formatted()) points in \(Int(Date().timeIntervalSince(start))) s"
        } catch is CancellationError {
            // Cancelled by the user: no message.
        } catch {
            errorMessage = Self.describe(error)
        }
        isBuildingCloud = false
    }

    private func prepareDepth(contents: ProjectContents,
                              document: Binding<ProjectDocument>,
                              useRefinedPoses: Bool,
                              progress: (@Sendable (String) -> Void)? = nil,
                              skipDepthModel: Bool = false) async throws -> DepthPreparedRun {
        // Each finished depth map is shown until the next one replaces it.
        let showPreview: @Sendable (DepthPreviewImage) -> Void = { image in
            Task { @MainActor in
                self.depthPreview = image
            }
        }
        defer {
            depthPreview = nil
        }
        let depth: DepthPreparedRun = try await DepthPipeline.prepare(contents: contents,
                                                                      store: PipelineModel.makeModelStore(),
                                                                      useRefinedPoses: useRefinedPoses,
                                                                      progress: progress,
                                                                      skipDepthModel: skipDepthModel,
                                                                      depthPreview: showPreview)
        depthStatuses = depth.statuses
        depthEstimatorNote = depth.estimatorNote
        warningMessage = depth.warnings.isEmpty ? nil : depth.warnings.joined(separator: " ")
        if !depth.estimatedMaps.isEmpty {
            // Cache the inferred maps in the project under their estimator, so the next run with that model skips it.
            document.wrappedValue.contents = ProjectBundle.withEstimatedDepthMaps(document.wrappedValue.contents,
                                                                                  depth.estimatedMaps,
                                                                                  estimator: depth.estimator)
        }
        return depth
    }

    /// Runs one session as a separate task, so `stop()` and `togglePause()` can reach it, and applies its
    /// progress. Returns the session's last terminal event (`finished`, `cancelled` or `failed`), if any, and the
    /// outcome of its run (nil when the run threw). A finished or cancelled run stores its checkpoint and, when
    /// training refined the poses, those poses in the same update. `viewNames` are the dataset's view names in order.
    private func consume(_ trainingSession: TrainingSession,
                         viewNames: [String],
                         document: Binding<ProjectDocument>) async -> (terminal: TrainingProgress?, outcome: TrainingOutcome?) {
        session = trainingSession
        // The run is a separate task so that `stop()` can cancel it. The stream ends when it returns.
        let task: Task<TrainingOutcome?, Never> = Task {
            do {
                return try await trainingSession.runWithOutcome()
            } catch {
                // Reported as a `.failed` progress event, which `apply` shows.
                return nil
            }
        }
        runTask = task
        // A stop requested before this task existed (depth preparation, the gap between rounds) must not be lost.
        if stopRequested {
            task.cancel()
        }
        var terminal: TrainingProgress?
        for await event in trainingSession.progress {
            apply(event, document: document)
            switch event.state {
            case .finished, .cancelled, .failed:
                terminal = event
            case .running, .paused:
                break
            }
        }
        // The stream ends when the run returns, so its outcome (the refined cameras) is ready here.
        let outcome: TrainingOutcome? = await task.value
        // The stream has ended, so no further autosave is handed in. Queued autosaves are written before the writer ends.
        let writer: AutosaveWriter? = autosaveWriter
        autosaveWriter = nil
        await writer?.finish()
        if let terminal {
            storeCheckpoint(for: terminal, outcome: outcome, viewNames: viewNames, document: document)
        }
        session = nil
        runTask = nil
        return (terminal, outcome)
    }

    /// Shows one progress event. Previews update the viewer. The checkpoint of a terminal state is stored by
    /// `storeCheckpoint`, once the run's outcome is known.
    private func apply(_ event: TrainingProgress, document: Binding<ProjectDocument>) {
        // Cumulative over the stored checkpoint and the finished rounds; equal to `event.iteration` for a run from scratch.
        totalIterations = iterationOffset + event.iteration
        if case .failed(let message) = event.state {
            errorMessage = message
        }
        if case .selection(let name) = event.phase {
            heldOutViewName = name
        }
        var stored: TrainingProgress = event
        stored.preview = nil
        progress = stored
        recordHistory(event)

        if let cloud = event.preview {
            viewer?.replaceCloud(cloud)
            editsTargetCheckpoint = false
        }
    }

    /// Adds one event to the dashboard history. Paused events stop the clock, the others restart it. A failed event
    /// records nothing. `totalIterations` already holds the cumulative iteration when this runs.
    private func recordHistory(_ event: TrainingProgress) {
        let now: Double = ProcessInfo.processInfo.systemUptime
        switch event.state {
        case .paused:
            history.pause(at: now)
        case .running, .finished, .cancelled:
            history.resume(at: now)
            let sample = TrainingHistory.Sample(iteration: totalIterations,
                                                loss: event.loss,
                                                psnr: event.psnr,
                                                gaussianCount: event.gaussianCount,
                                                iterationsPerSecond: event.iterationsPerSecond)
            history.append(sample, at: now)
            gpuMemoryBytes = Self.metalDevice?.currentAllocatedSize ?? 0
        case .failed:
            break
        }
    }

    /// Stores the checkpoint of a finished or cancelled run, and the refined poses of its outcome with it.
    /// Refined poses are stored only when the run produced one for each dataset view; otherwise the stored poses stay.
    private func storeCheckpoint(for event: TrainingProgress,
                                 outcome: TrainingOutcome?,
                                 viewNames: [String],
                                 document: Binding<ProjectDocument>) {
        switch event.state {
        case .finished, .cancelled:
            guard let cloud = event.preview else {
                return
            }
            // The checkpoint, its record and the refined poses are stored by the shared run logic.
            // The viewer holds the stored cloud now, so its base is the stored checkpoint again.
            editsTargetCheckpoint = true
            let stored: HeadlessTraining.StoredRun = HeadlessTraining.storingRun(
                into: document.wrappedValue.contents,
                cloud: cloud,
                event: event,
                iterationOffset: iterationOffset,
                heldOutView: heldOutView(for: event.phase),
                outcome: outcome,
                viewNames: viewNames,
                date: Date()
            )
            if let named = stored.refinedCameras {
                // The open viewer lists the cameras the model was trained with.
                viewer?.replaceCameras(named)
            }
            document.wrappedValue.contents = stored.contents
            // The library shows this checkpoint as the project's cover. The viewer holds the stored cloud now.
            if let viewer, let cover = ProjectCoverRenderer.jpeg(of: viewer) {
                document.wrappedValue.contents = ProjectBundle.withCover(document.wrappedValue.contents, jpeg: cover)
            }
        case .running, .paused, .failed:
            break
        }
    }

    /// The held-out view of a phase: named in `.selection`, remembered from it in `.final`, nil for `.single`.
    private func heldOutView(for phase: TrainingPhase) -> String? {
        switch phase {
        case .single:
            return nil
        case .selection(let name):
            return name
        case .final:
            return heldOutViewName
        }
    }

    func togglePause() {
        guard isTraining, let trainingSession = session else { return }
        let resume = isPaused
        Task {
            if resume {
                await trainingSession.resume()
            } else {
                await trainingSession.pause()
            }
        }
    }

    /// Cancels the run. The run stores its last completed model as a checkpoint.
    func stop() {
        stopRequested = true
        runTask?.cancel()
    }

    // MARK: - Autosave and recovery (v1.5)

    /// Looks for an autosave in the package folder when the project opens, and offers it when it is newer than the
    /// latest checkpoint (`RecoverySelection`).
    func checkForRecovery(contents: ProjectContents) async {
        guard let packageURL, !isTraining else { return }
        do {
            let autosave: AutosaveManifest? = try await ProjectImport.autosaveManifest(packageURL)
            let choice: RecoveryChoice = RecoverySelection.choose(autosave: autosave,
                                                                  latestCheckpoint: contents.manifest.checkpoints.last)
            pendingRecovery = choice == .autosave ? autosave : nil
        } catch {
            warningMessage = "The autosave of an interrupted run could not be read: \(Self.describe(error))"
        }
    }

    /// Stores the autosave as the latest checkpoint, with its optimizer state (exact resume), and marks the record as
    /// recovered. The autosave files stay until a save stores a checkpoint at least as new, so an unsaved recovery
    /// is offered again after a relaunch.
    func recoverAutosave(document: Binding<ProjectDocument>) async {
        guard let packageURL, !isTraining, pendingRecovery != nil else { return }
        do {
            guard let snapshot = try await ProjectImport.loadAutosave(packageURL) else {
                pendingRecovery = nil
                return
            }
            let record = CheckpointRecord(iteration: snapshot.manifest.iteration,
                                          gaussianCount: snapshot.cloud.count,
                                          psnr: nil,
                                          date: snapshot.manifest.date,
                                          recovered: true)
            var contents: ProjectContents = ProjectBundle.withCheckpoint(document.wrappedValue.contents,
                                                                         cloud: snapshot.cloud,
                                                                         record: record,
                                                                         optimizer: snapshot.optimizer)
            // The recovered checkpoint replaces what the viewer shows, and the cover follows it.
            document.wrappedValue.contents = contents
            pendingRecovery = nil
            viewer = nil
            progress = nil
            await restoreCheckpoint(contents, document: document)
            if let viewer, let cover = ProjectCoverRenderer.jpeg(of: viewer) {
                contents = ProjectBundle.withCover(document.wrappedValue.contents, jpeg: cover)
                document.wrappedValue.contents = contents
            }
        } catch {
            errorMessage = "The autosave could not be recovered: \(Self.describe(error))"
        }
    }

    /// Deletes the autosave files of the package. The banner goes away at once.
    func discardAutosave() {
        guard let packageURL else { return }
        pendingRecovery = nil
        Task {
            do {
                try await ProjectImport.removeAutosave(packageURL)
            } catch {
                self.errorMessage = "The autosave could not be deleted: \(Self.describe(error))"
            }
        }
    }

    /// The autosave handler of one session. Each autosave goes through a background writer into the package's autosave
    /// files. `offset` is the number of iterations the session starts after (the stored checkpoint and finished rounds),
    /// so the autosave records the cumulative count. Nil without a package folder.
    private func makeAutosaveHandler(offset: Int) -> AutosaveHandler? {
        guard let packageURL else { return nil }
        let writer = AutosaveWriter(packageURL: packageURL)
        autosaveWriter = writer
        return { autosave in
            let manifest = AutosaveManifest(
                iteration: offset + autosave.iteration,
                date: Date(),
                gaussianCount: autosave.cloud.count,
                configurationHash: AutosaveManifest.hashText(autosave.optimizerState.configurationHash))
            writer.submit(AutosaveSnapshot(manifest: manifest, cloud: autosave.cloud, optimizer: autosave.optimizerState))
        }
    }

    // MARK: - Messages

    static func describe(_ error: Error) -> String {
        if let datasetError = error as? DatasetError {
            switch datasetError {
            case .missingImages(let names):
                return "Images named by the capture are missing: \(names.prefix(5).joined(separator: ", "))."
            case .noViews:
                return "The capture has no views."
            default:
                return "The capture could not be read: \(String(describing: datasetError))."
            }
        }
        if let trainingError = error as? TrainingError {
            return "Training failed: \(String(describing: trainingError))."
        }
        return "The operation failed: \(String(describing: error))."
    }
}
