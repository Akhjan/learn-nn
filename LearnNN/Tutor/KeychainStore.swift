import Foundation
import Security

/// Minimal Keychain wrapper for the Anthropic API key (never stored in UserDefaults or iCloud).
enum KeychainStore {
    private static let service = "ax74n.LearnNN"
    static let apiKeyAccount = "anthropic-api-key"

    private static func baseQuery(_ account: String) -> [String: Any] {
        var q: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        #if os(macOS)
        q[kSecUseDataProtectionKeychain as String] = true
        #endif
        return q
    }

    static func read(_ account: String = apiKeyAccount) -> String? {
        var q = baseQuery(account)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    @discardableResult
    static func save(_ value: String, account: String = apiKeyAccount) -> Bool {
        delete(account)
        guard !value.isEmpty else { return true }
        var q = baseQuery(account)
        q[kSecValueData as String] = Data(value.utf8)
        q[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        return SecItemAdd(q as CFDictionary, nil) == errSecSuccess
    }

    static func delete(_ account: String = apiKeyAccount) {
        SecItemDelete(baseQuery(account) as CFDictionary)
    }
}
