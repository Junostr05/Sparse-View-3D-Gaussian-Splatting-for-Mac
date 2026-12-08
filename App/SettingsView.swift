import SwiftUI

/// Settings (Cmd-,). App-wide things live here, not in a project: the library folder and the models on this Mac
/// (depth models, the Depth Anything 3 package, LingBot-Map). Projects only choose which model they use.
struct SettingsView: View {
    let folder: LibraryFolder

    var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") {
                Form {
                    LibrarySettingsView(folder: folder)
                    UpdatesSection()
                }
                .formStyle(.grouped)
                .frame(width: 560)
            }
            Tab("Models", systemImage: "cpu") {
                ModelsSettingsView()
            }
        }
        .scenePadding()
    }
}

/// Every model the app can use, with its state and Download, Import or Remove. Changes here show in open projects the
/// next time their window becomes active.
struct ModelsSettingsView: View {
    @State private var pipeline = PipelineModel()

    var body: some View {
        Form {
            DepthModelSection(pipeline: pipeline, isTraining: false, isExpanded: .constant(true))
            LingBotModelSection(pipeline: pipeline, isExpanded: .constant(true))
            PoseFreeModelSection(pipeline: pipeline, isExpanded: .constant(true))
        }
        .formStyle(.grouped)
        .frame(width: 560, height: 620)
        .task {
            pipeline.refreshLingBot()
        }
    }
}
