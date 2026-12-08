import SwiftUI
import SplatCore
import SplatIO

/// The project's images as thumbnails with their state: posed (a camera exists in the viewer) or excluded. Selecting an
/// image moves the viewport to that image's camera. Thumbnails are content: no glass.
struct ProjectImageSidebar: View {
    let contents: ProjectContents
    let viewer: ViewerModel?
    @State private var selection: String?
    @State private var thumbnails: [String: CGImage] = [:]

    var body: some View {
        let names: [String] = contents.manifest.imageFiles
        let excluded: Set<String> = Set(contents.manifest.excludedImages)
        let posed: Set<String> = Set(viewer?.cameras.map(\.name) ?? [])
        List(selection: $selection) {
            Section {
                ForEach(names, id: \.self) { name in
                    row(name: name, isExcluded: excluded.contains(name), isPosed: posed.contains(name))
                        .tag(name)
                        .task(id: name) {
                            await loadThumbnail(name)
                        }
                }
            } header: {
                Text(summary(total: names.count, excluded: excluded.count, posed: posed.count))
            }
        }
        .overlay {
            if names.isEmpty {
                ContentUnavailableView("No images yet",
                                       systemImage: "photo.on.rectangle",
                                       description: Text("Add photos or a video in step 1 of the Workflow tab."))
            }
        }
        .onChange(of: selection) { _, name in
            guard let name, let viewer, let index = viewer.cameras.firstIndex(where: { $0.name == name }) else {
                return
            }
            viewer.goToCamera(index)
        }
    }

    private func row(name: String, isExcluded: Bool, isPosed: Bool) -> some View {
        HStack(spacing: 8) {
            Group {
                if let image = thumbnails[name] {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                } else {
                    Rectangle()
                        .fill(.quaternary)
                }
            }
            .frame(width: 48, height: 36)
            .clipShape(RoundedRectangle(cornerRadius: 4))
            .opacity(isExcluded ? 0.4 : 1)
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(isExcluded ? "Excluded" : (isPosed ? "Camera placed" : "No camera"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            if isPosed && !isExcluded {
                Image(systemName: "camera.viewfinder")
                    .foregroundStyle(.secondary)
                    .accessibilityLabel("Camera placed")
            }
        }
        .accessibilityElement(children: .combine)
        .help(isPosed ? "Select to view the scene from this image's camera." : name)
    }

    private func summary(total: Int, excluded: Int, posed: Int) -> String {
        var parts: [String] = ["\(total) images"]
        if posed > 0 {
            parts.append("\(posed) with camera")
        }
        if excluded > 0 {
            parts.append("\(excluded) excluded")
        }
        return parts.joined(separator: " · ")
    }

    private func loadThumbnail(_ name: String) async {
        guard thumbnails[name] == nil,
              let data = contents.files[ProjectLayout.imagesDirectory + "/" + name] else {
            return
        }
        if let image = await PipelineWork.thumbnail(data: data, maxSide: 96) {
            thumbnails[name] = image
        }
    }
}
