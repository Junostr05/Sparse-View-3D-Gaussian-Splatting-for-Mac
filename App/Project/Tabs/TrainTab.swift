import SwiftUI
import SplatCore

/// Steps 3 and 4 of the workflow: the point cloud and the optional Gaussian splat (TrainingSection) and, in Expert mode,
/// the Sparse-View Quality and Quality groups. Sections only: the Workflow tab puts them in its form.
struct TrainTab: View {
    let document: Binding<ProjectDocument>
    let model: ProjectModel
    let pipeline: PipelineModel
    let mode: InspectorMode
    @AppStorage("inspector.sparseViewExpanded") private var isSparseViewExpanded: Bool = true
    @AppStorage("inspector.qualityExpanded") private var isQualityExpanded: Bool = false

    var body: some View {
        let hasImages: Bool = !document.wrappedValue.contents.manifest.imageFiles.isEmpty
        Group {
            if hasImages {
                TrainingSection(document: document, model: model, pipeline: pipeline, mode: mode)
                if mode == .expert {
                    SparseViewSettingsSection(document: document,
                                              model: model,
                                              pipeline: pipeline,
                                              isExpanded: $isSparseViewExpanded)
                    QualitySettingsSection(document: document, model: model, isExpanded: $isQualityExpanded)
                }
            } else {
                Section {
                    Text("Steps 3 and 4 (point cloud and Gaussian splat) open once the capture has poses.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } header: {
                    Text("3 · Point Cloud")
                }
            }
        }
    }
}
