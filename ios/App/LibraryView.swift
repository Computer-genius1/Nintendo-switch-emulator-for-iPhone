import SwiftUI
import UniformTypeIdentifiers

struct LibraryView: View {
    @EnvironmentObject private var library: Library
    @Environment(\.scenePhase) private var phase
    @State private var playing: Game?
    @State private var picking = false
    @State private var showingAbout = false
    @State private var dropTargeted = false
    @State private var failure: ImportError?
    @State private var toDelete: Game?

    var body: some View {
        NavigationStack {
            ScrollView {
                addCard.padding([.horizontal, .top])
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 140, maximum: 200), spacing: 16, alignment: .top)], spacing: 20) {
                    ForEach(library.games) { game in tile(game) }
                }
                .padding()
            }
            .navigationTitle("Lantern")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showingAbout = true } label: { Label("About", systemImage: "info.circle") }
                }
            }
        }
        .onDrop(of: [.item], isTargeted: $dropTargeted) { providers in
            guard let provider = providers.first else { return false }
            run { try await library.add(provider) }
            return true
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.item, .folder]) { result in
            switch result {
            case .success(let url): run { try await library.add(url) }
            case .failure: failure = .unreadable
            }
        }
        .onOpenURL { url in run { try await library.add(url) } }
        .onChange(of: phase) { if $0 == .active { library.refresh() } }
        .fullScreenCover(item: $playing) { PlayerView(game: $0) }
        .sheet(isPresented: $showingAbout) { AboutView() }
        .alert(failure?.title ?? "", isPresented: Binding(get: { failure != nil }, set: { if !$0 { failure = nil } }), presenting: failure) { _ in
            Button("OK") {}
        } message: { Text($0.message) }
        .confirmationDialog("Delete this game from Lantern?", isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), titleVisibility: .visible, presenting: toDelete) { game in
            Button("Delete \(game.title)", role: .destructive) { library.delete(game) }
        }
    }

    /// Adds a game and starts it straight away.
    private func run(_ add: @escaping () async throws -> Game) {
        Task {
            do { playing = try await add() }
            catch let error as ImportError { failure = error }
            catch { failure = ImportError(title: "Couldn't add the file", message: error.localizedDescription) }
        }
    }

    private var addCard: some View {
        Button { picking = true } label: {
            VStack(spacing: 8) {
                Image(systemName: dropTargeted ? "arrow.down.circle.fill" : "plus.circle").font(.largeTitle)
                Text(dropTargeted ? "Let go to play" : "Drop a game here").font(.headline)
                Text("or tap to choose a .nro file. It starts right away.").font(.subheadline).foregroundStyle(.secondary)
            }
            .multilineTextAlignment(.center)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 24)
            .background(dropTargeted ? AnyShapeStyle(.tint.opacity(0.2)) : AnyShapeStyle(.quaternary.opacity(0.5)), in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.tint, style: StrokeStyle(lineWidth: 2, dash: [8, 6])).opacity(dropTargeted ? 1 : 0.5))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("add")
    }

    private func tile(_ game: Game) -> some View {
        Button { playing = game } label: {
            VStack(alignment: .leading, spacing: 6) {
                Group {
                    if let icon = game.icon { Image(uiImage: icon).resizable() }
                    else { ZStack { Rectangle().fill(.quaternary); Image(systemName: "gamecontroller").font(.largeTitle).foregroundStyle(.secondary) } }
                }
                .aspectRatio(1, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 14))
                Text(game.title).font(.subheadline.weight(.semibold)).lineLimit(2)
                if !game.author.isEmpty { Text(game.author).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
            }
            .multilineTextAlignment(.leading)
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(game.isBuiltIn ? "demo" : game.url.lastPathComponent)
        .contextMenu {
            if !game.isBuiltIn { Button(role: .destructive) { toDelete = game } label: { Label("Delete", systemImage: "trash") } }
        }
    }
}

struct AboutView: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage("swapFaceButtons") private var swapFaceButtons = false
    @AppStorage("smoothScaling") private var smoothScaling = false
    @AppStorage("allowNetwork") private var allowNetwork = true
    @AppStorage("useGraphicsChip") private var useGraphicsChip = true
    @AppStorage("alwaysShowControls") private var alwaysShowControls = false

    private var notices: String {
        Bundle.main.url(forResource: "THIRD_PARTY", withExtension: "md").flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("What it runs") {
                    Text("Homebrew programs (.nro) and packaged programs that aren't encrypted (.nsp, or a folder with their extracted files). Ones with heavy 3D graphics can be slow. Games as sold are encrypted and don't work.")
                    Text("Games you add and the emulated SD card are in the Files app, under On My iPhone › Lantern.")
                }
                Section {
                    Toggle("Swap A/B and X/Y", isOn: $swapFaceButtons)
                    Toggle("Always show touch controls", isOn: $alwaysShowControls)
                } header: { Text("Game controller") } footer: {
                    Text("By default buttons match by position: the right button is A and the bottom button is B. Touch controls normally hide while a controller is connected.")
                }
                Section {
                    Toggle("Smooth scaling", isOn: $smoothScaling)
                    Toggle("Draw 3D with the graphics chip", isOn: $useGraphicsChip)
                } header: { Text("Picture") } footer: {
                    Text("Turn the graphics chip off if 3D looks wrong; it is slower without. Takes effect the next time a program starts.")
                }
                Section {
                    Toggle("Let programs use the network", isOn: $allowNetwork)
                } header: { Text("Network") } footer: {
                    Text("Programs can then reach the internet and devices on your Wi-Fi. Takes effect the next time a program starts.")
                }
                Section("Licences") { Text(notices).font(.caption2.monospaced()) }
                Section { Text("Lantern is an independent project. It isn't affiliated with or endorsed by any console maker.").font(.footnote) }
            }
            .navigationTitle("About")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}
