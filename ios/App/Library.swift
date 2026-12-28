import SwiftUI
import UniformTypeIdentifiers

struct Game: Identifiable, Hashable {
    let url: URL
    let title: String
    let author: String
    let icon: UIImage?
    let isBuiltIn: Bool
    var id: URL { url }

    init(url: URL, isBuiltIn: Bool = false) {
        var title = [CChar](repeating: 0, count: 0x200)
        var author = [CChar](repeating: 0, count: 0x100)
        var data = Data(count: 1 << 20)
        let capacity = data.count
        let size = data.withUnsafeMutableBytes { raw in
            emu_read_metadata(url.path, &title, title.count, &author, author.count,
                              raw.bindMemory(to: UInt8.self).baseAddress, capacity)
        }
        let name = String(cString: title)
        self.url = url
        self.title = name.isEmpty ? url.deletingPathExtension().lastPathComponent : name
        self.author = String(cString: author)
        self.icon = size > 0 && size <= capacity ? UIImage(data: data.prefix(size)) : nil
        self.isBuiltIn = isBuiltIn
    }
    static func == (a: Game, b: Game) -> Bool { a.url == b.url }
    func hash(into h: inout Hasher) { h.combine(url) }
}

struct ImportError: LocalizedError {
    let title: String
    let message: String
    var errorDescription: String? { message }

    static let packagedGame = ImportError(
        title: "This game is encrypted",
        message: "Games from the store or a cartridge (NSP or XCI) are encrypted, and Lantern can't decrypt them. It runs homebrew programs (.nro) and packages that aren't encrypted.")
    static let unknown = ImportError(
        title: "Not a program Lantern can run",
        message: "Lantern runs homebrew programs, which end in .nro, and packages that aren't encrypted. If you downloaded a ZIP, open it in the Files app first and use the .nro file inside.")
    static let unreadable = ImportError(title: "Couldn't open the file", message: "The file couldn't be read. Make sure it has finished downloading, then try again.")
}

/// The games folder. Everything lives in the app's Documents folder, so it also shows up in Files.
@MainActor
final class Library: ObservableObject {
    @Published private(set) var games: [Game] = []

    nonisolated static let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    nonisolated static let gamesFolder = documents.appendingPathComponent("Games", isDirectory: true)
    nonisolated static let sdFolder = documents.appendingPathComponent("SD Card", isDirectory: true)

    init() {
        for folder in [Self.gamesFolder, Self.sdFolder] {
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        refresh()
    }

    func refresh() {
        let files = (try? FileManager.default.contentsOfDirectory(at: Self.gamesFolder, includingPropertiesForKeys: nil)) ?? []
        var found = files.filter { [EMU_FILE_HOMEBREW, EMU_FILE_PROGRAM].contains(emu_identify($0.path)) }.map { Game(url: $0) }
        found.sort { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
        if let demo = Bundle.main.url(forResource: "demo", withExtension: "nro") { found.append(Game(url: demo, isBuiltIn: true)) }
        games = found
    }

    func delete(_ game: Game) {
        guard !game.isBuiltIn else { return }
        try? FileManager.default.removeItem(at: game.url)
        refresh()
    }

    /// Checks a file and copies it into the library, replacing an older copy with the same name.
    nonisolated static func copyIn(_ source: URL) throws -> URL {
        let scoped = source.startAccessingSecurityScopedResource()
        defer { if scoped { source.stopAccessingSecurityScopedResource() } }
        var outcome: Result<URL, Error> = .failure(ImportError.unreadable)
        var coordinationError: NSError?
        // Coordination makes iCloud download the file first when necessary.
        NSFileCoordinator().coordinate(readingItemAt: source, options: .withoutChanges, error: &coordinationError) { url in
            let kind = emu_identify(url.path)
            outcome = Result {
                switch kind {
                case EMU_FILE_HOMEBREW, EMU_FILE_PROGRAM: break
                case EMU_FILE_PACKAGED_GAME: throw ImportError.packagedGame
                case EMU_FILE_UNREADABLE: throw ImportError.unreadable
                default: throw ImportError.unknown
                }
                let fm = FileManager.default
                let target = gamesFolder.appendingPathComponent(url.lastPathComponent)
                if url.standardizedFileURL.resolvingSymlinksInPath() == target.standardizedFileURL.resolvingSymlinksInPath() { return target }
                let temporary = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                try fm.copyItem(at: url, to: temporary)
                if fm.fileExists(atPath: target.path) {
                    _ = try fm.replaceItemAt(target, withItemAt: temporary)
                } else {
                    try fm.moveItem(at: temporary, to: target)
                }
                return target
            }
            // iOS leaves its own copy of files opened from other apps in the Inbox. Drop it once the file is added or refused.
            let inbox = documents.appendingPathComponent("Inbox", isDirectory: true)
            let refused = kind == EMU_FILE_PACKAGED_GAME || kind == EMU_FILE_UNKNOWN
            if (try? outcome.get()) != nil || refused,
               url.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath().path == inbox.standardizedFileURL.resolvingSymlinksInPath().path {
                try? FileManager.default.removeItem(at: url)
            }
        }
        if let coordinationError { throw coordinationError }
        return try outcome.get()
    }

    func add(_ source: URL) async throws -> Game {
        let url = try await Task.detached(priority: .userInitiated) { try Self.copyIn(source) }.value
        refresh()
        return Game(url: url)
    }

    func add(_ provider: NSItemProvider) async throws -> Game {
        guard let type = provider.registeredTypeIdentifiers.first else { throw ImportError.unreadable }
        // The temporary file only exists during the callback, so it is copied right there.
        let url: URL = try await withCheckedThrowingContinuation { done in
            _ = provider.loadFileRepresentation(forTypeIdentifier: type) { url, error in
                guard let url else { done.resume(throwing: error ?? ImportError.unreadable); return }
                done.resume(with: Result { try Self.copyIn(url) })
            }
        }
        refresh()
        return Game(url: url)
    }
}
