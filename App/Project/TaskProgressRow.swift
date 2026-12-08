import SwiftUI

/// The one progress row of every long step (poses, point cloud): a spinner, what is happening now with counts and time,
/// and a Cancel button when the step can be stopped. System controls only; the row sits in a Form section.
struct TaskProgressRow: View {
    let status: String
    var onCancel: (() -> Void)?

    var body: some View {
        HStack(spacing: 8) {
            ProgressView()
                .controlSize(.small)
            Text(status)
                .monospacedDigit()
                .lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)
            if let onCancel {
                Button("Cancel", role: .cancel, action: onCancel)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Stop this step. Nothing changes in the project.")
            }
        }
        .accessibilityElement(children: .combine)
    }
}
