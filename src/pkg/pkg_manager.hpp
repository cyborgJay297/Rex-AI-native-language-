#pragma once

#include <map>
#include <string>
#include <vector>

namespace rex {

struct SemVer {
    int major = 0;
    int minor = 0;
    int patch = 0;

    static SemVer parse(const std::string& s);
    std::string to_string() const;
    int compare(const SemVer& o) const;
    bool operator==(const SemVer& o) const { return compare(o) == 0; }
    bool operator<(const SemVer& o) const { return compare(o) < 0; }
    bool operator<=(const SemVer& o) const { return compare(o) <= 0; }
    bool operator>(const SemVer& o) const { return compare(o) > 0; }
    bool operator>=(const SemVer& o) const { return compare(o) >= 0; }
};

bool semver_satisfies(const SemVer& v, const std::string& constraint);

struct PackageDep {
    std::string name;
    std::string constraint; // e.g., "^1.0.0", ">=0.2.0", "1.2.3"
};

struct RegistryPackageVersion {
    std::string version;
    std::string sha256;
    std::string source_path; // local path or http(s) URL
    std::string description;
    std::vector<PackageDep> dependencies;
};

struct LockEntry {
    std::string name;
    std::string version;
    std::string sha256;
    std::string source;
    std::vector<std::string> dependencies;
};

class PackageManager {
public:
    explicit PackageManager(std::string project_dir = ".", std::string registry_dir = "");

    int cmd_init(const std::string& name);
    int cmd_add(const std::string& pkg, const std::string& constraint = "");
    int cmd_remove(const std::string& pkg);
    int cmd_install();
    int cmd_update();
    int cmd_list();
    int cmd_search(const std::string& query);
    int cmd_info(const std::string& pkg);

private:
    std::string project_dir_;
    std::string registry_dir_;
    std::string cache_dir_;
    std::string install_dir_;

    std::string toml_path() const;
    std::string lock_path() const;

    struct Manifest {
        std::string name = "my_rex_app";
        std::string version = "0.1.0";
        std::string registry;
        std::map<std::string, std::string> deps;
    };

    Manifest read_manifest() const;
    void write_manifest(const Manifest& m) const;
    std::vector<LockEntry> read_lock() const;
    void write_lock(const std::vector<LockEntry>& entries) const;

    std::map<std::string, std::vector<RegistryPackageVersion>> load_registry() const;
    std::vector<LockEntry> resolve_dependencies(
        const Manifest& m,
        const std::map<std::string, std::vector<RegistryPackageVersion>>& reg) const;
    struct StagedEntry {
        LockEntry entry;
        std::string cached_file;
        std::string staged_file;
        bool from_cache = false;
    };

    std::vector<StagedEntry> stage_and_verify(const std::vector<LockEntry>& lock) const;
    void commit_staged(const std::vector<StagedEntry>& staged) const;
};

} // namespace rex
