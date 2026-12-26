#include "naim/state/sqlite_store.h"
#include "naim/state/assignment_repository.h"
#include "naim/state/auth_repository.h"
#include "naim/security/crypto_utils.h"
#include "naim/state/controller_settings_repository.h"
#include "naim/state/desired_state_repository.h"
#include "naim/state/desired_state_sqlite_codec.h"
#include "naim/state/disk_runtime_repository.h"
#include "naim/state/event_repository.h"
#include "naim/state/plane_generation_conflict.h"
#include "naim/state/plane_runtime_token.h"
#include "naim/state/interaction_owner_removal.h"
#include "naim/state/interaction_repository.h"
#include "naim/state/model_library_repository.h"
#include "naim/state/model_training_repository.h"
#include "naim/state/network_snapshot_repository.h"
#include "naim/state/node_availability_repository.h"
#include "naim/state/observation_repository.h"
#include "naim/state/plane_repository.h"
#include "naim/state/registered_host_repository.h"
#include "naim/state/retention_repository.h"
#include "naim/state/scheduler_repository.h"
#include "naim/state/skills_factory_repository.h"
#include "naim/state/sqlite_statement.h"
#include "naim/state/sqlite_store_schema.h"
#include "naim/state/sqlite_store_support.h"
#include "naim/state/state_json.h"
#include "naim/state/store_transaction.h"
#include "naim/state/stored_placement_upgrade.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <sqlite3.h>

namespace naim {

namespace {

using sqlite_store_support::AsSqlite;
using sqlite_store_support::AvailabilityOverrideFromStatement;
using sqlite_store_support::EnsureColumn;
using sqlite_store_support::Exec;
using sqlite_store_support::ToColumnText;

// Keep each string literal below the MSVC size limit.
constexpr const char *kBootstrapSql = R"SQL(
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS planes (
    name TEXT PRIMARY KEY,
    shared_disk_name TEXT NOT NULL,
    storage_namespace TEXT NOT NULL DEFAULT '',
    control_root TEXT NOT NULL DEFAULT '',
    artifacts_root TEXT NOT NULL DEFAULT '',
    plane_mode TEXT NOT NULL DEFAULT 'compute',
    bootstrap_model_json TEXT NOT NULL DEFAULT '',
    interaction_settings_json TEXT NOT NULL DEFAULT '',
    desired_state_json TEXT NOT NULL DEFAULT '',
    inference_config_json TEXT NOT NULL DEFAULT '',
    gateway_config_json TEXT NOT NULL DEFAULT '',
    runtime_gpu_nodes_json TEXT NOT NULL DEFAULT '',
    generation INTEGER NOT NULL DEFAULT 1,
    applied_generation INTEGER NOT NULL DEFAULT 0,
    rebalance_iteration INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP

);

CREATE TABLE IF NOT EXISTS nodes (
    name TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    execution_mode TEXT NOT NULL DEFAULT 'mixed',
    state TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS registered_hosts (
    node_name TEXT PRIMARY KEY,
    advertised_address TEXT NOT NULL DEFAULT '',
    public_key_base64 TEXT NOT NULL DEFAULT '',
    controller_public_key_fingerprint TEXT NOT NULL DEFAULT '',
    transport_mode TEXT NOT NULL DEFAULT 'out',
    execution_mode TEXT NOT NULL DEFAULT 'mixed',
    registration_state TEXT NOT NULL DEFAULT 'registered',
    onboarding_key_hash TEXT NOT NULL DEFAULT '',
    onboarding_state TEXT NOT NULL DEFAULT 'none',
    derived_role TEXT NOT NULL DEFAULT 'ineligible',
    role_reason TEXT NOT NULL DEFAULT '',
    storage_role_enabled INTEGER NOT NULL DEFAULT 0,
    pool TEXT NOT NULL DEFAULT '',
    last_inventory_scan_at TEXT NOT NULL DEFAULT '',
    session_state TEXT NOT NULL DEFAULT 'disconnected',
    session_token TEXT NOT NULL DEFAULT '',
    session_expires_at TEXT NOT NULL DEFAULT '',
    session_host_sequence INTEGER NOT NULL DEFAULT 0,
    session_controller_sequence INTEGER NOT NULL DEFAULT 0,
    capabilities_json TEXT NOT NULL DEFAULT '{}',
    status_message TEXT NOT NULL DEFAULT '',
    last_session_at TEXT NOT NULL DEFAULT '',
    last_heartbeat_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS host_peer_links (
    observer_node_name TEXT NOT NULL,
    peer_node_name TEXT NOT NULL,
    peer_endpoint TEXT NOT NULL DEFAULT '',
    local_interface TEXT NOT NULL DEFAULT '',
    remote_address TEXT NOT NULL DEFAULT '',
    seen_udp INTEGER NOT NULL DEFAULT 0,
    tcp_reachable INTEGER NOT NULL DEFAULT 0,
    rtt_ms INTEGER NOT NULL DEFAULT 0,
    last_seen_at TEXT NOT NULL DEFAULT '',
    last_probe_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(observer_node_name, peer_node_name)
);

CREATE INDEX IF NOT EXISTS idx_host_peer_links_peer
    ON host_peer_links(peer_node_name, observer_node_name);

CREATE TABLE IF NOT EXISTS file_transfer_tickets (
    ticket_id TEXT PRIMARY KEY,
    source_node_name TEXT NOT NULL,
    requester_node_name TEXT NOT NULL,
    source_paths_json TEXT NOT NULL DEFAULT '[]',
    expires_at TEXT NOT NULL,
    max_chunk_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_validated_at TEXT NOT NULL DEFAULT '',
    requester_controller_fingerprint TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS file_upload_tickets (
    purpose TEXT NOT NULL DEFAULT 'file',
    ticket_id TEXT PRIMARY KEY,
    target_node_name TEXT NOT NULL,
    uploader_node_name TEXT NOT NULL,
    target_relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    if_missing INTEGER NOT NULL DEFAULT 1,
    expires_at TEXT NOT NULL,
    max_chunk_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_validated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login_at TEXT NOT NULL DEFAULT '',
    disabled INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS webauthn_credentials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    credential_id TEXT NOT NULL UNIQUE,
    public_key TEXT NOT NULL,
    counter INTEGER NOT NULL DEFAULT 0,
    transports_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_used_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS registration_invites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT NOT NULL UNIQUE,
    created_by_user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    used_by_user_id INTEGER,
    used_at TEXT NOT NULL DEFAULT '',
    revoked_at TEXT NOT NULL DEFAULT '',
    target_user_id INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (used_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS user_ssh_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    public_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT NOT NULL DEFAULT '',
    last_used_at TEXT NOT NULL DEFAULT '',
    UNIQUE (user_id, fingerprint),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    session_kind TEXT NOT NULL,
    plane_name TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT NOT NULL DEFAULT '',
    last_used_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS login_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL,
    max_uses INTEGER NOT NULL DEFAULT 1,
    use_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_used_at TEXT NOT NULL DEFAULT '',
    last_used_ip TEXT NOT NULL DEFAULT '',
    revoked_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_login_links_user
    ON login_links(user_id, revoked_at, expires_at);

CREATE TABLE IF NOT EXISTS installation_grants (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    plan_fingerprint TEXT NOT NULL,
    node_public_key_pem TEXT NOT NULL,
    node_key_fingerprint TEXT NOT NULL,
    account_manifest_json TEXT NOT NULL DEFAULT '[]',
    expires_at TEXT NOT NULL,
    created_by_user_id INTEGER,
    exchange_id TEXT NOT NULL DEFAULT '',
    response_envelope_json TEXT NOT NULL DEFAULT '',
    receipt_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    exchanged_at TEXT NOT NULL DEFAULT '',
    acknowledged_at TEXT NOT NULL DEFAULT '',
    revoked_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_installation_grants_status
    ON installation_grants(expires_at, acknowledged_at, revoked_at);

CREATE TABLE IF NOT EXISTS auth_audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    outcome TEXT NOT NULL,
    actor_user_id INTEGER,
    grant_id TEXT NOT NULL DEFAULT '',
    remote_addr TEXT NOT NULL DEFAULT '',
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (actor_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_audit_events_grant_created
    ON auth_audit_events(grant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS secured_connection_users (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    public_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    search_text TEXT NOT NULL DEFAULT '',
    last_authorized_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS secured_connection_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    plane_name TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT NOT NULL DEFAULT '',
    last_used_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES secured_connection_users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_secured_connection_sessions_plane
    ON secured_connection_sessions(plane_name, user_id);

CREATE TABLE IF NOT EXISTS secured_connection_auth_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plane_name TEXT NOT NULL DEFAULT '',
    user_id TEXT NOT NULL DEFAULT '',
    user_name TEXT NOT NULL DEFAULT '',
    fingerprint TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    outcome TEXT NOT NULL,
    remote_addr TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_secured_connection_auth_log_plane_created
    ON secured_connection_auth_log(plane_name, created_at DESC);

CREATE TABLE IF NOT EXISTS model_library_download_jobs (
    id TEXT PRIMARY KEY,
    job_kind TEXT NOT NULL DEFAULT 'download',
    status TEXT NOT NULL DEFAULT 'queued',
    phase TEXT NOT NULL DEFAULT 'queued',
    model_id TEXT NOT NULL DEFAULT '',
    node_name TEXT NOT NULL DEFAULT '',
    target_root TEXT NOT NULL DEFAULT '',
    target_subdir TEXT NOT NULL DEFAULT '',
    detected_source_format TEXT NOT NULL DEFAULT '',
    desired_output_format TEXT NOT NULL DEFAULT '',
    source_urls_json TEXT NOT NULL DEFAULT '[]',
    target_paths_json TEXT NOT NULL DEFAULT '[]',
    quantizations_json TEXT NOT NULL DEFAULT '[]',
    retained_output_paths_json TEXT NOT NULL DEFAULT '[]',
    current_item TEXT NOT NULL DEFAULT '',
    staging_directory TEXT NOT NULL DEFAULT '',
    bytes_total INTEGER,
    bytes_done INTEGER NOT NULL DEFAULT 0,
    part_count INTEGER NOT NULL DEFAULT 0,
    keep_base_gguf INTEGER NOT NULL DEFAULT 1,
    error_message TEXT NOT NULL DEFAULT '',
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    transport TEXT NOT NULL DEFAULT 'xet'
);

)SQL" R"SQL(
CREATE TABLE IF NOT EXISTS model_training_runs (
    id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_training_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'queued',
    phase TEXT NOT NULL DEFAULT 'queued',
    method TEXT NOT NULL DEFAULT 'sft_lora',
    runner_profile TEXT NOT NULL DEFAULT 'hf-trl-sft',
    model_id TEXT NOT NULL DEFAULT '',
    base_model_path TEXT NOT NULL DEFAULT '',
    dataset_source TEXT NOT NULL DEFAULT '',
    dataset_format TEXT NOT NULL DEFAULT '',
    node_name TEXT NOT NULL DEFAULT '',
    output_root TEXT NOT NULL DEFAULT '',
    output_name TEXT NOT NULL DEFAULT '',
    adapter_artifact_path TEXT NOT NULL DEFAULT '',
    progress_store_path TEXT NOT NULL DEFAULT '',
    training_config_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT NOT NULL DEFAULT '',
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- The user that submitted a job. A job without a row has no user owner.
CREATE TABLE IF NOT EXISTS model_training_job_owners (
    job_id TEXT PRIMARY KEY,
    owner_user_id INTEGER NOT NULL
);

-- The skill records are in the canonical skills RocksDB store. This table is
-- only the ID index for the foreign keys of plane_skill_bindings.
CREATE TABLE IF NOT EXISTS skills_factory_skills (
    id TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS skills_factory_groups (
    path TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS plane_skill_bindings (
    plane_name TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    session_ids_json TEXT NOT NULL DEFAULT '[]',
    naim_links_json TEXT NOT NULL DEFAULT '[]',
    allowed_effects_json TEXT NOT NULL DEFAULT '["read"]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (plane_name, skill_id),
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (skill_id) REFERENCES skills_factory_skills(id) ON DELETE CASCADE
);

-- Calls of program skills through the plane tool skill_run. An open call
-- expires 24 hours after its last change, a finished call 30 days after it
-- finished.
CREATE TABLE IF NOT EXISTS skill_calls (
    id TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    owner_kind TEXT NOT NULL DEFAULT '',
    owner_user_id INTEGER,
    session_id TEXT NOT NULL DEFAULT '',
    knowledge_json TEXT NOT NULL DEFAULT '{}',
    tool_call_id TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    package_sha256 TEXT NOT NULL DEFAULT '',
    arguments_json TEXT NOT NULL DEFAULT '{}',
    journal_json TEXT NOT NULL DEFAULT '[]',
    pending_json TEXT NOT NULL DEFAULT 'null',
    status TEXT NOT NULL,
    result_json TEXT NOT NULL DEFAULT 'null',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    placement TEXT NOT NULL DEFAULT 'plane',
    client_journal_json TEXT NOT NULL DEFAULT '[]',
    revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TEXT NOT NULL,
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE
);

-- Keys of the data that program skills keep in the plane Knowledge Vault:
-- one row per key of a namespace (plane, owner, root skill). expires_at is
-- in epoch milliseconds, 0 when the key does not expire.
CREATE TABLE IF NOT EXISTS skill_data_keys (
    plane_name TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    root_skill_id TEXT NOT NULL,
    key_sha256 TEXT NOT NULL,
    block_id TEXT NOT NULL,
    bytes INTEGER NOT NULL DEFAULT 0,
    expires_at INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (plane_name, owner_key, root_skill_id, key_sha256),
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE
);

-- Device grants for the declared public reads of program skill packages
-- (see SkillEgressGrantRecord). expires_at_ms is in epoch milliseconds.
CREATE TABLE IF NOT EXISTS skill_egress_grants (
    grant_id TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    package_sha256 TEXT NOT NULL,
    authorization_json TEXT NOT NULL,
    egress_json TEXT NOT NULL,
    issuer_device_id TEXT NOT NULL,
    expires_at_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT NOT NULL DEFAULT '',
    issuer_principal TEXT NOT NULL DEFAULT '',
    owner_principal TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_skill_egress_grants_skill
    ON skill_egress_grants(plane_name, skill_id, package_sha256);

-- Skill versions that one model does not use (see SkillModelBlockRecord).
CREATE TABLE IF NOT EXISTS skill_model_blocks (
    model_plane TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_plane, skill_id, version),
    FOREIGN KEY (model_plane) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (skill_id) REFERENCES skills_factory_skills(id) ON DELETE CASCADE
);

-- Background jobs in which the model creates a program skill.
CREATE TABLE IF NOT EXISTS skill_authoring_jobs (
    id TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    owner_kind TEXT NOT NULL DEFAULT '',
    owner_user_id INTEGER,
    session_id TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL,
    skill_id TEXT NOT NULL DEFAULT '',
    extends_json TEXT NOT NULL DEFAULT 'null',
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL DEFAULT '{}',
    notified INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_skill_authoring_jobs_status
    ON skill_authoring_jobs(status, created_at);

CREATE INDEX IF NOT EXISTS idx_skill_authoring_jobs_session
    ON skill_authoring_jobs(plane_name, session_id);

CREATE TABLE IF NOT EXISTS interaction_sessions (
    session_id TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    owner_kind TEXT NOT NULL DEFAULT 'anonymous',
    owner_user_id INTEGER,
    auth_session_kind TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'active',
    last_used_at TEXT NOT NULL DEFAULT '',
    archived_at TEXT NOT NULL DEFAULT '',
    archive_path TEXT NOT NULL DEFAULT '',
    archive_codec TEXT NOT NULL DEFAULT '',
    archive_sha256 TEXT NOT NULL DEFAULT '',
    context_state_json TEXT NOT NULL DEFAULT '{}',
    latest_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_context_tokens INTEGER NOT NULL DEFAULT 0,
    compression_state TEXT NOT NULL DEFAULT 'none',
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (owner_user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_interaction_sessions_owner
    ON interaction_sessions(plane_name, owner_kind, owner_user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS interaction_subject_bindings (
    plane_name TEXT NOT NULL,
    service_account_id TEXT NOT NULL,
    subject_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (plane_name, service_account_id, subject_hash),
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS interaction_messages (
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    kind TEXT NOT NULL,
    content_json TEXT NOT NULL DEFAULT 'null',
    usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id, seq),
    FOREIGN KEY (session_id) REFERENCES interaction_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS interaction_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_range_start INTEGER NOT NULL DEFAULT 0,
    turn_range_end INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES interaction_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS interaction_archives (
    session_id TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    owner_kind TEXT NOT NULL DEFAULT 'anonymous',
    owner_user_id INTEGER,
    archive_path TEXT NOT NULL DEFAULT '',
    archive_codec TEXT NOT NULL DEFAULT '',
    archive_sha256 TEXT NOT NULL DEFAULT '',
    archived_at TEXT NOT NULL DEFAULT '',
    restore_state TEXT NOT NULL DEFAULT 'archived',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES interaction_sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (owner_user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS controller_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS plane_nodes (
    plane_name TEXT NOT NULL,
    node_name TEXT NOT NULL,
    PRIMARY KEY (plane_name, node_name),
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (node_name) REFERENCES nodes(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS node_gpus (
    node_name TEXT NOT NULL,
    gpu_device TEXT NOT NULL,
    memory_mb INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (node_name, gpu_device),
    FOREIGN KEY (node_name) REFERENCES nodes(name) ON DELETE CASCADE
);

)SQL" R"SQL(
CREATE TABLE IF NOT EXISTS virtual_disks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    plane_name TEXT NOT NULL,
    owner_name TEXT NOT NULL,
    node_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    host_path TEXT NOT NULL,
    container_path TEXT NOT NULL,
    size_gb INTEGER NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (name, node_name),
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (node_name) REFERENCES nodes(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS disk_runtime_state (
    disk_name TEXT NOT NULL,
    plane_name TEXT NOT NULL,
    node_name TEXT NOT NULL,
    image_path TEXT NOT NULL DEFAULT '',
    filesystem_type TEXT NOT NULL DEFAULT '',
    loop_device TEXT NOT NULL DEFAULT '',
    mount_point TEXT NOT NULL DEFAULT '',
    runtime_state TEXT NOT NULL DEFAULT '',
    attached_at TEXT NOT NULL DEFAULT '',
    mounted_at TEXT NOT NULL DEFAULT '',
    last_verified_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status_message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (disk_name, node_name),
    FOREIGN KEY (node_name) REFERENCES nodes(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS instances (
    name TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    node_name TEXT NOT NULL,
    role TEXT NOT NULL,
    state TEXT NOT NULL,
    image TEXT NOT NULL,
    command TEXT NOT NULL,
    private_disk_name TEXT NOT NULL,
    shared_disk_name TEXT NOT NULL,
    gpu_device TEXT,
    placement_mode TEXT NOT NULL DEFAULT 'manual',
    share_mode TEXT NOT NULL DEFAULT 'exclusive',
    gpu_fraction REAL NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 100,
    preemptible INTEGER NOT NULL DEFAULT 0,
    memory_cap_mb INTEGER,
    memory_limit_mb INTEGER,
    memory_swap_limit_mb INTEGER,
    private_disk_size_gb INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (plane_name) REFERENCES planes(name) ON DELETE CASCADE,
    FOREIGN KEY (node_name) REFERENCES nodes(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS instance_dependencies (
    instance_name TEXT NOT NULL,
    dependency_name TEXT NOT NULL,
    PRIMARY KEY (instance_name, dependency_name),
    FOREIGN KEY (instance_name) REFERENCES instances(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS instance_environment (
    instance_name TEXT NOT NULL,
    env_key TEXT NOT NULL,
    env_value TEXT NOT NULL,
    PRIMARY KEY (instance_name, env_key),
    FOREIGN KEY (instance_name) REFERENCES instances(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS instance_labels (
    instance_name TEXT NOT NULL,
    label_key TEXT NOT NULL,
    label_value TEXT NOT NULL,
    PRIMARY KEY (instance_name, label_key),
    FOREIGN KEY (instance_name) REFERENCES instances(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS instance_published_ports (
    instance_name TEXT NOT NULL,
    host_ip TEXT NOT NULL,
    host_port INTEGER NOT NULL,
    container_port INTEGER NOT NULL,
    PRIMARY KEY (instance_name, host_ip, host_port, container_port),
    FOREIGN KEY (instance_name) REFERENCES instances(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS host_assignments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_name TEXT NOT NULL,
    plane_name TEXT NOT NULL,
    desired_generation INTEGER NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    assignment_type TEXT NOT NULL,
    desired_state_json TEXT NOT NULL,
    artifacts_root TEXT NOT NULL,
    status TEXT NOT NULL,
    status_message TEXT NOT NULL DEFAULT '',
    progress_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_host_assignments_node_status_updated
    ON host_assignments(node_name, status, updated_at, id);

CREATE INDEX IF NOT EXISTS idx_host_assignments_plane_node_id
    ON host_assignments(plane_name, node_name, id);

CREATE TABLE IF NOT EXISTS node_availability_overrides (
    node_name TEXT PRIMARY KEY,
    availability TEXT NOT NULL,
    status_message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rollout_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plane_name TEXT NOT NULL DEFAULT '',
    desired_generation INTEGER NOT NULL,
    step INTEGER NOT NULL,
    worker_name TEXT NOT NULL,
    action TEXT NOT NULL,
    target_node_name TEXT NOT NULL,
    target_gpu_device TEXT NOT NULL,
    victim_worker_names_json TEXT NOT NULL DEFAULT '[]',
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    status_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS host_observations (
    node_name TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    applied_generation INTEGER,
    last_assignment_id INTEGER,
    status TEXT NOT NULL,
    status_message TEXT NOT NULL DEFAULT '',
    observed_state_json TEXT NOT NULL DEFAULT '',
    runtime_status_json TEXT NOT NULL DEFAULT '',
    instance_runtime_json TEXT NOT NULL DEFAULT '',
    gpu_telemetry_json TEXT NOT NULL DEFAULT '',
    disk_telemetry_json TEXT NOT NULL DEFAULT '',
    network_telemetry_json TEXT NOT NULL DEFAULT '',
    cpu_telemetry_json TEXT NOT NULL DEFAULT '',
    heartbeat_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS event_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plane_name TEXT NOT NULL DEFAULT '',
    node_name TEXT NOT NULL DEFAULT '',
    worker_name TEXT NOT NULL DEFAULT '',
    assignment_id INTEGER,
    rollout_action_id INTEGER,
    category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_event_log_created_at
    ON event_log(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_event_log_plane_name
    ON event_log(plane_name);
CREATE INDEX IF NOT EXISTS idx_event_log_node_name
    ON event_log(node_name);
CREATE INDEX IF NOT EXISTS idx_event_log_worker_name
    ON event_log(worker_name);
CREATE INDEX IF NOT EXISTS idx_event_log_category
    ON event_log(category);

CREATE TABLE IF NOT EXISTS knowledge_vault_services (
    service_id TEXT PRIMARY KEY,
    node_name TEXT NOT NULL,
    image TEXT NOT NULL,
    endpoint_host TEXT NOT NULL,
    endpoint_port INTEGER NOT NULL,
    desired_state_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'stopped',
    status_message TEXT NOT NULL DEFAULT '',
    schema_version TEXT NOT NULL DEFAULT '',
    index_epoch TEXT NOT NULL DEFAULT '',
    latest_event_sequence INTEGER NOT NULL DEFAULT 0,
    lineage_id TEXT NOT NULL DEFAULT '',
    head_event_hash TEXT NOT NULL DEFAULT '',
    placement_generation INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS knowledge_vault_candidates (
    service_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    status_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (service_id, node_name)
);

CREATE TABLE IF NOT EXISTS knowledge_replica_merge_schedules (
    plane_id TEXT NOT NULL,
    capsule_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    cadence TEXT NOT NULL DEFAULT 'daily',
    next_run_at TEXT NOT NULL DEFAULT '',
    last_checkpoint_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'scheduled',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (plane_id, capsule_id, service_id)
);

CREATE TABLE IF NOT EXISTS scheduler_plane_runtime (
    plane_name TEXT PRIMARY KEY,
    active_action TEXT NOT NULL DEFAULT '',
    active_worker_name TEXT NOT NULL DEFAULT '',
    phase TEXT NOT NULL DEFAULT '',
    action_generation INTEGER NOT NULL DEFAULT 0,
    stable_samples INTEGER NOT NULL DEFAULT 0,
    rollback_attempt_count INTEGER NOT NULL DEFAULT 0,
    source_node_name TEXT NOT NULL DEFAULT '',
    source_gpu_device TEXT NOT NULL DEFAULT '',
    target_node_name TEXT NOT NULL DEFAULT '',
    target_gpu_device TEXT NOT NULL DEFAULT '',
    previous_state_json TEXT NOT NULL DEFAULT '',
    status_message TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS scheduler_worker_runtime (
    worker_name TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    last_move_at TEXT NOT NULL DEFAULT '',
    last_eviction_at TEXT NOT NULL DEFAULT '',
    last_verified_generation INTEGER,
    last_scheduler_phase TEXT NOT NULL DEFAULT '',
    last_status_message TEXT NOT NULL DEFAULT '',
    manual_intervention_required INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS scheduler_node_runtime (
    node_name TEXT PRIMARY KEY,
    plane_name TEXT NOT NULL,
    last_move_at TEXT NOT NULL DEFAULT '',
    last_verified_generation INTEGER,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
)SQL";

constexpr const char *kKnowledgeOwnerSecretKey = "knowledge_owner_secret";

std::string PlaneRuntimeTokenSettingKey(const std::string &plane_name) {
  return "plane_runtime_token:" + plane_name;
}

std::string NewPlaneRuntimeToken() {
  return ComputeSha256Hex(RandomTokenBase64(48));
}

DesiredState WithoutPlaneRuntimeToken(DesiredState state) {
  RemovePlaneRuntimeToken(&state);
  return state;
}

std::vector<HostAssignment> WithPlaneRuntimeTokens(
    ControllerStore *store,
    const std::vector<HostAssignment> &assignments) {
  std::vector<HostAssignment> result = assignments;
  for (auto &assignment : result) {
    if (assignment.assignment_type != "apply-node-state" ||
        assignment.desired_state_json.empty()) {
      continue;
    }
    const auto payload = nlohmann::json::parse(
        assignment.desired_state_json, nullptr, false);
    if (!payload.is_object() || !payload.contains("plane_name") ||
        !payload.contains("instances")) {
      continue;
    }
    DesiredState state =
        DeserializeDesiredStateJson(assignment.desired_state_json);
    const bool uses_token = std::any_of(
        state.instances.begin(),
        state.instances.end(),
        [](const InstanceSpec &instance) {
          return UsesPlaneRuntimeToken(instance.role);
        });
    const bool user_kv = state.protected_plane && state.inference.runtime_engine == "llama.cpp" &&
                         state.inference.enable_prefix_caching;
    if (!uses_token && !user_kv && state.plane_links.empty()) {
      continue;
    }
    const std::string token = store->LoadOrCreatePlaneRuntimeToken(
        state.plane_name.empty() ? assignment.plane_name : state.plane_name);
    bool updated = SetPlaneRuntimeToken(&state, token);
    // A plane link gets the key and the link address of the replica node. The
    // hostd of the replica node reports this address (see `link_address` in
    // the host capabilities).
    for (auto &link : state.plane_links) {
      link.key = PlaneLinkKey(token);
      const auto host = store->LoadRegisteredHost(link.to_node);
      if (host.has_value()) {
        const auto capabilities =
            nlohmann::json::parse(host->capabilities_json, nullptr, false);
        if (capabilities.is_object() && capabilities.contains("link_address") &&
            capabilities.at("link_address").is_string()) {
          link.to_address = capabilities.at("link_address").get<std::string>();
        }
      }
      updated = true;
    }
    if (updated) {
      assignment.desired_state_json = SerializeDesiredStateJson(state);
    }
  }
  return result;
}

// An expired ticket cannot be validated again. Each insert removes a bounded
// number of expired tickets, so the table does not grow without limit.
void DeleteExpiredTickets(sqlite3 *db, const std::string &table) {
  SqliteStatement statement(
      db, "DELETE FROM " + table + " WHERE rowid IN (SELECT rowid FROM " +
              table +
              " WHERE expires_at < strftime('%Y-%m-%d %H:%M:%S', 'now')"
              " LIMIT 1000);");
  statement.StepDone();
}

} // namespace

ControllerStore::ControllerStore(std::string db_path)
    : db_path_(std::move(db_path)) {
  const std::filesystem::path path(db_path_);
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }

  sqlite3 *db = nullptr;
  if (sqlite3_open(db_path_.c_str(), &db) != SQLITE_OK) {
    const std::string message =
        db == nullptr ? "unknown sqlite open error" : sqlite3_errmsg(db);
    if (db != nullptr) {
      sqlite3_close(db);
    }
    throw std::runtime_error("failed to open sqlite db '" + db_path_ +
                             "': " + message);
  }
  // Some store operations use a fresh connection without Initialize().
  if (sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_FKEY, 1, nullptr) != SQLITE_OK) {
    const std::string message = sqlite3_errmsg(db);
    sqlite3_close(db);
    throw std::runtime_error("failed to enable sqlite foreign keys for '" +
                             db_path_ + "': " + message);
  }
  if (sqlite3_busy_timeout(db, 10000) != SQLITE_OK) {
    const std::string message = sqlite3_errmsg(db);
    sqlite3_close(db);
    throw std::runtime_error("failed to configure sqlite busy timeout for '" +
                             db_path_ + "': " + message);
  }
  try {
    skills_factory_repository_ = std::make_unique<SkillsFactoryRepository>(db);
  } catch (...) {
    sqlite3_close(db);
    throw;
  }
  db_ = db;
}

ControllerStore::~ControllerStore() {
  if (db_ != nullptr) {
    sqlite3_close(AsSqlite(db_));
  }
}

void ControllerStore::Initialize() {
  skills_factory_repository_->Initialize([&] {
    sqlite_store_schema::InitializeSchema(AsSqlite(db_), kBootstrapSql);
  });
}

void ControllerStore::ReplaceDesiredState(const DesiredState &state,
                                          int generation) {
  ReplaceDesiredState(state, generation, 0);
}

void ControllerStore::ReplaceDesiredState(const DesiredState &state,
                                          int generation,
                                          int rebalance_iteration,
                                          std::optional<int> expected_generation) {
  const DesiredState stored_state = WithoutPlaneRuntimeToken(state);
  const auto transaction = BeginTransaction();
  if (expected_generation.has_value()) {
    RequireGeneration(state.plane_name, *expected_generation);
  }
  if (!LoadPlane(state.plane_name)) {
    // An older version, or a request during the deletion, can leave tokens of
    // a deleted plane with this name.
    DeletePlaneTokens(state.plane_name, "plane-creation");
  }
  DesiredStateRepository(AsSqlite(db_))
      .ReplaceDesiredState(stored_state, generation, rebalance_iteration);
  transaction->Commit();
}

void ControllerStore::RequireGeneration(const std::string &plane_name,
                                        int expected) const {
  const int current = LoadDesiredGeneration(plane_name).value_or(0);
  if (current != expected) {
    throw PlaneGenerationConflict(plane_name, expected, current);
  }
}

void ControllerStore::ReplaceDesiredState(const DesiredState &state) {
  ReplaceDesiredState(state, 1);
}

std::optional<DesiredState> ControllerStore::LoadDesiredState() const {
  auto state = DesiredStateRepository(AsSqlite(db_)).LoadDesiredState();
  if (state.has_value()) {
    RemovePlaneRuntimeToken(&*state);
  }
  return state;
}

std::optional<DesiredState>
ControllerStore::LoadDesiredState(const std::string &plane_name) const {
  auto state =
      DesiredStateRepository(AsSqlite(db_)).LoadDesiredState(plane_name);
  if (state.has_value()) {
    RemovePlaneRuntimeToken(&*state);
  }
  return state;
}

std::vector<DesiredState> ControllerStore::LoadDesiredStates() const {
  auto states = DesiredStateRepository(AsSqlite(db_)).LoadDesiredStates();
  for (auto &state : states) {
    RemovePlaneRuntimeToken(&state);
  }
  return states;
}

std::optional<int> ControllerStore::LoadDesiredGeneration() const {
  return DesiredStateRepository(AsSqlite(db_)).LoadDesiredGeneration();
}

std::optional<int>
ControllerStore::LoadDesiredGeneration(const std::string &plane_name) const {
  return DesiredStateRepository(AsSqlite(db_))
      .LoadDesiredGeneration(plane_name);
}

std::optional<int> ControllerStore::LoadRebalanceIteration() const {
  return DesiredStateRepository(AsSqlite(db_)).LoadRebalanceIteration();
}

std::optional<int>
ControllerStore::LoadRebalanceIteration(const std::string &plane_name) const {
  return DesiredStateRepository(AsSqlite(db_))
      .LoadRebalanceIteration(plane_name);
}

std::vector<PlaneRecord> ControllerStore::LoadPlanes() const {
  return PlaneRepository(AsSqlite(db_)).LoadPlanes();
}

std::optional<PlaneRecord>
ControllerStore::LoadPlane(const std::string &plane_name) const {
  return PlaneRepository(AsSqlite(db_)).LoadPlane(plane_name);
}

void ControllerStore::UpsertRegisteredHost(const RegisteredHostRecord &host) {
  RegisteredHostRepository(AsSqlite(db_)).UpsertRegisteredHost(host);
}

bool ControllerStore::ConsumeHostSessionNonce(const std::string &node_name,
                                              const std::string &nonce,
                                              const std::string &expires_at) {
  return RegisteredHostRepository(AsSqlite(db_))
      .ConsumeHostSessionNonce(node_name, nonce, expires_at);
}

std::optional<RegisteredHostRecord>
ControllerStore::LoadRegisteredHost(const std::string &node_name) const {
  return RegisteredHostRepository(AsSqlite(db_)).LoadRegisteredHost(node_name);
}

std::vector<RegisteredHostRecord> ControllerStore::LoadRegisteredHosts(
    const std::optional<std::string> &node_name) const {
  return RegisteredHostRepository(AsSqlite(db_)).LoadRegisteredHosts(node_name);
}

bool ControllerStore::UpdateRegisteredHostPool(const std::string &node_name,
                                               const std::string &pool) {
  return RegisteredHostRepository(AsSqlite(db_)).UpdateRegisteredHostPool(node_name, pool);
}

void ControllerStore::UpsertHostPeerLink(const HostPeerLinkRecord &link) {
  SqliteStatement statement(
      AsSqlite(db_),
      "INSERT INTO host_peer_links("
      "observer_node_name, peer_node_name, peer_endpoint, local_interface, "
      "remote_address,"
      "seen_udp, tcp_reachable, rtt_ms, last_seen_at, last_probe_at, updated_at"
      ") VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, CURRENT_TIMESTAMP)"
      " ON CONFLICT(observer_node_name, peer_node_name) DO UPDATE SET"
      " peer_endpoint = excluded.peer_endpoint,"
      " local_interface = excluded.local_interface,"
      " remote_address = excluded.remote_address,"
      " seen_udp = excluded.seen_udp,"
      " tcp_reachable = excluded.tcp_reachable,"
      " rtt_ms = excluded.rtt_ms,"
      " last_seen_at = excluded.last_seen_at,"
      " last_probe_at = excluded.last_probe_at,"
      " updated_at = CURRENT_TIMESTAMP;");
  statement.BindText(1, link.observer_node_name);
  statement.BindText(2, link.peer_node_name);
  statement.BindText(3, link.peer_endpoint);
  statement.BindText(4, link.local_interface);
  statement.BindText(5, link.remote_address);
  statement.BindInt(6, link.seen_udp ? 1 : 0);
  statement.BindInt(7, link.tcp_reachable ? 1 : 0);
  statement.BindInt(8, link.rtt_ms);
  statement.BindText(9, link.last_seen_at);
  statement.BindText(10, link.last_probe_at);
  statement.StepDone();
}

int ControllerStore::DeleteStaleHostPeerLinks(
    const std::string &cutoff_timestamp) {
  SqliteStatement statement(AsSqlite(db_),
                            "DELETE FROM host_peer_links "
                            "WHERE (last_seen_at = '' OR last_seen_at < ?1) "
                            "AND (last_probe_at = '' OR last_probe_at < ?1);");
  statement.BindText(1, cutoff_timestamp);
  statement.StepDone();
  return sqlite3_changes(AsSqlite(db_));
}

std::vector<HostPeerLinkRecord> ControllerStore::LoadHostPeerLinks(
    const std::optional<std::string> &observer_node_name,
    const std::optional<std::string> &peer_node_name) const {
  std::string sql = "SELECT observer_node_name, peer_node_name, peer_endpoint, "
                    "local_interface,"
                    " remote_address, seen_udp, tcp_reachable, rtt_ms, "
                    "last_seen_at, last_probe_at,"
                    " updated_at FROM host_peer_links";
  std::vector<std::string> clauses;
  if (observer_node_name.has_value()) {
    clauses.push_back("observer_node_name = ?" +
                      std::to_string(clauses.size() + 1));
  }
  if (peer_node_name.has_value()) {
    clauses.push_back("peer_node_name = ?" +
                      std::to_string(clauses.size() + 1));
  }
  if (!clauses.empty()) {
    sql += " WHERE ";
    for (std::size_t index = 0; index < clauses.size(); ++index) {
      if (index > 0) {
        sql += " AND ";
      }
      sql += clauses[index];
    }
  }
  sql += " ORDER BY observer_node_name ASC, peer_node_name ASC;";

  SqliteStatement statement(AsSqlite(db_), sql);
  int bind_index = 1;
  if (observer_node_name.has_value()) {
    statement.BindText(bind_index++, *observer_node_name);
  }
  if (peer_node_name.has_value()) {
    statement.BindText(bind_index++, *peer_node_name);
  }

  std::vector<HostPeerLinkRecord> links;
  while (statement.StepRow()) {
    HostPeerLinkRecord link;
    link.observer_node_name = ToColumnText(statement.raw(), 0);
    link.peer_node_name = ToColumnText(statement.raw(), 1);
    link.peer_endpoint = ToColumnText(statement.raw(), 2);
    link.local_interface = ToColumnText(statement.raw(), 3);
    link.remote_address = ToColumnText(statement.raw(), 4);
    link.seen_udp = sqlite3_column_int(statement.raw(), 5) != 0;
    link.tcp_reachable = sqlite3_column_int(statement.raw(), 6) != 0;
    link.rtt_ms = sqlite3_column_int(statement.raw(), 7);
    link.last_seen_at = ToColumnText(statement.raw(), 8);
    link.last_probe_at = ToColumnText(statement.raw(), 9);
    link.updated_at = ToColumnText(statement.raw(), 10);
    links.push_back(std::move(link));
  }
  return links;
}

void ControllerStore::InsertFileTransferTicket(
    const FileTransferTicketRecord &ticket) {
  const auto &fingerprint = ticket.requester_controller_fingerprint;
  if (ticket.requester_node_name.empty() == fingerprint.empty() ||
      (!fingerprint.empty() && (fingerprint.size() != 64 ||
       !std::all_of(fingerprint.begin(), fingerprint.end(), [](unsigned char c) {
         return (c >= 'a' && c <= 'f') || (c >= '0' && c <= '9');
       }))))
    throw std::invalid_argument("A file ticket needs exactly one real worker or controller requester.");

  DeleteExpiredTickets(AsSqlite(db_), "file_transfer_tickets");
  SqliteStatement statement(AsSqlite(db_),
                            "INSERT INTO file_transfer_tickets("
                            "ticket_id, source_node_name, requester_node_name, "
                            "source_paths_json, expires_at,"
                            "max_chunk_bytes, requester_controller_fingerprint"
                            ") VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7);");
  statement.BindText(1, ticket.ticket_id);
  statement.BindText(2, ticket.source_node_name);
  statement.BindText(3, ticket.requester_node_name);
  statement.BindText(4, ticket.source_paths_json);
  statement.BindText(5, ticket.expires_at);
  statement.BindInt(6, static_cast<int>(ticket.max_chunk_bytes));
  statement.BindText(7, ticket.requester_controller_fingerprint);
  statement.StepDone();
}

std::optional<FileTransferTicketRecord>
ControllerStore::LoadFileTransferTicket(const std::string &ticket_id) const {
  SqliteStatement statement(
      AsSqlite(db_),
      "SELECT ticket_id, source_node_name, requester_node_name, "
      "source_paths_json,"
      " expires_at, max_chunk_bytes, created_at, last_validated_at, requester_controller_fingerprint"
      " FROM file_transfer_tickets WHERE ticket_id = ?1;");
  statement.BindText(1, ticket_id);
  if (!statement.StepRow()) {
    return std::nullopt;
  }
  FileTransferTicketRecord ticket;
  ticket.ticket_id = ToColumnText(statement.raw(), 0);
  ticket.source_node_name = ToColumnText(statement.raw(), 1);
  ticket.requester_node_name = ToColumnText(statement.raw(), 2);
  ticket.source_paths_json = ToColumnText(statement.raw(), 3);
  ticket.expires_at = ToColumnText(statement.raw(), 4);
  ticket.max_chunk_bytes =
      static_cast<std::uintmax_t>(sqlite3_column_int64(statement.raw(), 5));
  ticket.created_at = ToColumnText(statement.raw(), 6);
  ticket.last_validated_at = ToColumnText(statement.raw(), 7);
  ticket.requester_controller_fingerprint = ToColumnText(statement.raw(), 8);
  return ticket;
}

bool ControllerStore::MarkFileTransferTicketValidated(
    const std::string &ticket_id, const std::string &validated_at) {
  SqliteStatement statement(AsSqlite(db_),
                            "UPDATE file_transfer_tickets SET "
                            "last_validated_at = ?2 WHERE ticket_id = ?1;");
  statement.BindText(1, ticket_id);
  statement.BindText(2, validated_at);
  statement.StepDone();
  return sqlite3_changes(AsSqlite(db_)) > 0;
}

void ControllerStore::InsertFileUploadTicket(
    const FileUploadTicketRecord &ticket) {
  DeleteExpiredTickets(AsSqlite(db_), "file_upload_tickets");
  SqliteStatement statement(
      AsSqlite(db_),
      "INSERT INTO file_upload_tickets("
      "ticket_id, target_node_name, uploader_node_name, "
      "target_relative_path, sha256,"
      "size_bytes, if_missing, expires_at, max_chunk_bytes, purpose"
      ") VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);");
  statement.BindText(1, ticket.ticket_id);
  statement.BindText(2, ticket.target_node_name);
  statement.BindText(3, ticket.uploader_node_name);
  statement.BindText(4, ticket.target_relative_path);
  statement.BindText(5, ticket.sha256);
  statement.BindInt64(6, static_cast<sqlite3_int64>(ticket.size_bytes));
  statement.BindInt(7, ticket.if_missing ? 1 : 0);
  statement.BindText(8, ticket.expires_at);
  statement.BindInt64(9, static_cast<sqlite3_int64>(ticket.max_chunk_bytes));
  statement.BindText(10, ticket.purpose);
  statement.StepDone();
}

std::optional<FileUploadTicketRecord>
ControllerStore::LoadFileUploadTicket(const std::string &ticket_id) const {
  SqliteStatement statement(AsSqlite(db_),
                            "SELECT ticket_id, target_node_name, "
                            "uploader_node_name, target_relative_path,"
                            " sha256, size_bytes, if_missing, expires_at, "
                            "max_chunk_bytes, created_at,"
                            " last_validated_at, purpose"
                            " FROM file_upload_tickets WHERE ticket_id = ?1;");
  statement.BindText(1, ticket_id);
  if (!statement.StepRow()) {
    return std::nullopt;
  }
  FileUploadTicketRecord ticket;
  ticket.ticket_id = ToColumnText(statement.raw(), 0);
  ticket.target_node_name = ToColumnText(statement.raw(), 1);
  ticket.uploader_node_name = ToColumnText(statement.raw(), 2);
  ticket.target_relative_path = ToColumnText(statement.raw(), 3);
  ticket.sha256 = ToColumnText(statement.raw(), 4);
  ticket.size_bytes =
      static_cast<std::uintmax_t>(sqlite3_column_int64(statement.raw(), 5));
  ticket.if_missing = sqlite3_column_int(statement.raw(), 6) != 0;
  ticket.expires_at = ToColumnText(statement.raw(), 7);
  ticket.max_chunk_bytes =
      static_cast<std::uintmax_t>(sqlite3_column_int64(statement.raw(), 8));
  ticket.created_at = ToColumnText(statement.raw(), 9);
  ticket.last_validated_at = ToColumnText(statement.raw(), 10);
  ticket.purpose = ToColumnText(statement.raw(), 11);
  return ticket;
}

bool ControllerStore::MarkFileUploadTicketValidated(
    const std::string &ticket_id, const std::string &validated_at) {
  SqliteStatement statement(AsSqlite(db_),
                            "UPDATE file_upload_tickets SET last_validated_at "
                            "= ?2 WHERE ticket_id = ?1;");
  statement.BindText(1, ticket_id);
  statement.BindText(2, validated_at);
  statement.StepDone();
  return sqlite3_changes(AsSqlite(db_)) > 0;
}

int ControllerStore::LoadUserCount() const {
  return AuthRepository(AsSqlite(db_)).LoadUserCount();
}

std::optional<UserRecord> ControllerStore::LoadUserById(int user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadUserById(user_id);
}

std::optional<UserRecord>
ControllerStore::LoadUserByUsername(const std::string &username) const {
  return AuthRepository(AsSqlite(db_)).LoadUserByUsername(username);
}

std::vector<UserRecord> ControllerStore::LoadUsers() const {
  return AuthRepository(AsSqlite(db_)).LoadUsers();
}

UserRecord ControllerStore::CreateBootstrapAdmin(const std::string &username) {
  return AuthRepository(AsSqlite(db_)).CreateBootstrapAdmin(username);
}

UserRecord
ControllerStore::CreateInvitedUser(const std::string &invite_token_hash,
                                   const std::string &username) {
  return AuthRepository(AsSqlite(db_))
      .CreateInvitedUser(invite_token_hash, username);
}

bool ControllerStore::SetTrainingOperator(int user_id, bool enabled) {
  return AuthRepository(AsSqlite(db_)).SetTrainingOperator(user_id, enabled);
}

UserAccessUpdateResult
ControllerStore::UpdateUserAccess(int user_id, const std::string &role,
                                  bool disabled,
                                  const std::string &changed_at) {
  return AuthRepository(AsSqlite(db_))
      .UpdateUserAccess(user_id, role, disabled, changed_at);
}

void ControllerStore::UpdateUserLastLoginAt(int user_id,
                                            const std::string &last_login_at) {
  AuthRepository(AsSqlite(db_)).UpdateUserLastLoginAt(user_id, last_login_at);
}

void ControllerStore::InsertWebAuthnCredential(
    const WebAuthnCredentialRecord &credential) {
  AuthRepository(AsSqlite(db_)).InsertWebAuthnCredential(credential);
}

void ControllerStore::UpdateWebAuthnCredentialCounter(
    const std::string &credential_id, std::uint32_t counter,
    const std::string &last_used_at) {
  AuthRepository(AsSqlite(db_))
      .UpdateWebAuthnCredentialCounter(credential_id, counter, last_used_at);
}

std::vector<WebAuthnCredentialRecord>
ControllerStore::LoadWebAuthnCredentialsForUser(int user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadWebAuthnCredentialsForUser(user_id);
}

std::optional<WebAuthnCredentialRecord>
ControllerStore::LoadWebAuthnCredentialById(
    const std::string &credential_id) const {
  return AuthRepository(AsSqlite(db_))
      .LoadWebAuthnCredentialById(credential_id);
}

bool ControllerStore::DeleteWebAuthnCredential(int user_id,
                                               int credential_row_id) {
  return AuthRepository(AsSqlite(db_))
      .DeleteWebAuthnCredential(user_id, credential_row_id);
}

RegistrationInviteRecord ControllerStore::CreateRegistrationInvite(
    int created_by_user_id, const std::string &token_hash,
    const std::string &expires_at, int target_user_id) {
  return AuthRepository(AsSqlite(db_))
      .CreateRegistrationInvite(created_by_user_id, token_hash, expires_at,
                                target_user_id);
}

std::optional<RegistrationInviteRecord>
ControllerStore::LoadRegistrationInviteByTokenHash(
    const std::string &token_hash) const {
  return AuthRepository(AsSqlite(db_))
      .LoadRegistrationInviteByTokenHash(token_hash);
}

std::vector<RegistrationInviteRecord>
ControllerStore::LoadActiveRegistrationInvites() const {
  return AuthRepository(AsSqlite(db_)).LoadActiveRegistrationInvites();
}

bool ControllerStore::RevokeRegistrationInvite(int invite_id,
                                               const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_))
      .RevokeRegistrationInvite(invite_id, revoked_at);
}

std::optional<UserRecord> ControllerStore::EnrollInvitedCredential(
    const std::string &hash, const std::string &username, int target_id, InvitedCredential credential) {
  return AuthRepository(AsSqlite(db_))
      .EnrollInvitedCredential(hash, username, target_id, std::move(credential));
}

void ControllerStore::InsertUserSshKey(const UserSshKeyRecord &ssh_key) {
  AuthRepository(AsSqlite(db_)).InsertUserSshKey(ssh_key);
}

std::vector<UserSshKeyRecord>
ControllerStore::LoadActiveUserSshKeys(int user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadActiveUserSshKeys(user_id);
}

std::optional<UserSshKeyRecord>
ControllerStore::LoadActiveUserSshKeyByFingerprint(
    int user_id, const std::string &fingerprint) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveUserSshKeyByFingerprint(user_id, fingerprint);
}

std::optional<UserSshKeyRecord>
ControllerStore::LoadActiveUserSshKeyById(int ssh_key_id) const {
  return AuthRepository(AsSqlite(db_)).LoadActiveUserSshKeyById(ssh_key_id);
}

bool ControllerStore::RevokeUserSshKey(int ssh_key_id,
                                       const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_)).RevokeUserSshKey(ssh_key_id, revoked_at);
}

void ControllerStore::TouchUserSshKey(int ssh_key_id,
                                      const std::string &last_used_at) {
  AuthRepository(AsSqlite(db_)).TouchUserSshKey(ssh_key_id, last_used_at);
}

bool ControllerStore::InsertAuthSession(const AuthSessionRecord &session) {
  return AuthRepository(AsSqlite(db_)).InsertAuthSession(session);
}

std::optional<AuthSessionRecord> ControllerStore::LoadActiveAuthSession(
    const std::string &token_hash,
    const std::optional<std::string> &session_kind,
    const std::optional<std::string> &plane_name) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveAuthSession(token_hash, session_kind, plane_name);
}

std::vector<AuthSessionRecord>
ControllerStore::LoadActiveAuthSessionsForUser(int user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadActiveAuthSessionsForUser(user_id);
}

bool ControllerStore::RevokeAuthSession(const std::string &token_hash,
                                        const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_)).RevokeAuthSession(token_hash, revoked_at);
}

int ControllerStore::RevokeAuthSessionsForUser(int user_id,
                                               const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_))
      .RevokeAuthSessionsForUser(user_id, revoked_at);
}


bool ControllerStore::TouchAuthSession(const std::string &token_hash,
                                       const std::string &last_used_at) {
  return AuthRepository(AsSqlite(db_))
      .TouchAuthSession(token_hash, last_used_at);
}
LoginLinkRecord ControllerStore::InsertLoginLink(const LoginLinkRecord &link) {
  return AuthRepository(AsSqlite(db_)).InsertLoginLink(link);
}

std::vector<LoginLinkRecord>
ControllerStore::LoadLoginLinksForUser(int user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadLoginLinksForUser(user_id);
}

std::optional<LoginLinkRecord>
ControllerStore::LoadLoginLinkById(int link_id) const {
  return AuthRepository(AsSqlite(db_)).LoadLoginLinkById(link_id);
}

std::optional<LoginLinkRecord>
ControllerStore::UseLoginLink(const std::string &token_hash,
                              const std::string &used_at,
                              const std::string &used_ip) {
  return AuthRepository(AsSqlite(db_))
      .UseLoginLink(token_hash, used_at, used_ip);
}

std::optional<int> ControllerStore::RevokeLoginLink(
    int user_id, int link_id, const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_))
      .RevokeLoginLink(user_id, link_id, revoked_at);
}

void ControllerStore::InsertServiceAccount(
    const ServiceAccountRecord &account) {
  AuthRepository(AsSqlite(db_)).InsertServiceAccount(account);
}

void ControllerStore::UpsertServiceAccount(
    const ServiceAccountRecord &account) {
  AuthRepository(AsSqlite(db_)).UpsertServiceAccount(account);
}

std::vector<ServiceAccountRecord>
ControllerStore::LoadServiceAccounts(bool include_revoked) const {
  return AuthRepository(AsSqlite(db_)).LoadServiceAccounts(include_revoked);
}

std::optional<ServiceAccountRecord>
ControllerStore::LoadActiveServiceAccountByTokenHash(
    const std::string &token_hash) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveServiceAccountByTokenHash(token_hash);
}

std::optional<ServiceAccountRecord>
ControllerStore::LoadServiceAccountById(const std::string &id) const {
  return AuthRepository(AsSqlite(db_)).LoadServiceAccountById(id);
}

std::optional<ServiceAccountRecord>
ControllerStore::LoadServiceAccountByName(const std::string &name) const {
  return AuthRepository(AsSqlite(db_)).LoadServiceAccountByName(name);
}

bool ControllerStore::RotateServiceAccount(const std::string &id,
                                           const std::string &token_hash,
                                           const std::string &rotated_at) {
  return AuthRepository(AsSqlite(db_))
      .RotateServiceAccount(id, token_hash, rotated_at);
}

bool ControllerStore::RevokeServiceAccount(const std::string &id,
                                           const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_)).RevokeServiceAccount(id, revoked_at);
}

bool ControllerStore::TouchServiceAccount(const std::string &id,
                                          const std::string &last_used_at) {
  return AuthRepository(AsSqlite(db_)).TouchServiceAccount(id, last_used_at);
}

void ControllerStore::InsertInstallationGrant(
    const InstallationGrantRecord &grant) {
  AuthRepository(AsSqlite(db_)).InsertInstallationGrant(grant);
}

std::optional<InstallationGrantRecord>
ControllerStore::LoadActiveInstallationGrantByTokenHash(
    const std::string &token_hash) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveInstallationGrantByTokenHash(token_hash);
}

std::optional<InstallationGrantRecord>
ControllerStore::LoadInstallationGrantById(const std::string &id) const {
  return AuthRepository(AsSqlite(db_)).LoadInstallationGrantById(id);
}

std::vector<InstallationGrantRecord>
ControllerStore::LoadInstallationGrants(bool include_terminal) const {
  return AuthRepository(AsSqlite(db_))
      .LoadInstallationGrants(include_terminal);
}

bool ControllerStore::CompleteInstallationGrantExchange(
    const std::string &id, const std::string &exchange_id,
    const std::string &response_envelope_json,
    const std::string &receipt_hash, const std::string &exchanged_at,
    const std::vector<ServiceAccountRecord> &accounts) {
  return AuthRepository(AsSqlite(db_))
      .CompleteInstallationGrantExchange(id, exchange_id,
                                         response_envelope_json, receipt_hash,
                                         exchanged_at, accounts);
}

bool ControllerStore::AcknowledgeInstallationGrant(
    const std::string &id, const std::string &receipt_hash,
    const std::string &acknowledged_at) {
  return AuthRepository(AsSqlite(db_))
      .AcknowledgeInstallationGrant(id, receipt_hash, acknowledged_at);
}

bool ControllerStore::RevokeInstallationGrant(
    const std::string &id, const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_))
      .RevokeInstallationGrant(id, revoked_at);
}

void ControllerStore::InsertAuthAuditEvent(
    const AuthAuditEventRecord &event) {
  AuthRepository(AsSqlite(db_)).InsertAuthAuditEvent(event);
}

std::vector<AuthAuditEventRecord> ControllerStore::LoadAuthAuditEvents(
    const std::optional<std::string> &grant_id, int limit) const {
  return AuthRepository(AsSqlite(db_)).LoadAuthAuditEvents(grant_id, limit);
}

void ControllerStore::UpsertSecuredConnectionUser(
    const SecuredConnectionUserRecord &user) {
  AuthRepository(AsSqlite(db_)).UpsertSecuredConnectionUser(user);
}

std::optional<SecuredConnectionUserRecord>
ControllerStore::LoadActiveSecuredConnectionUser(
    const std::string &user_id) const {
  return AuthRepository(AsSqlite(db_)).LoadActiveSecuredConnectionUser(user_id);
}

std::optional<SecuredConnectionUserRecord>
ControllerStore::LoadActiveSecuredConnectionUserByNameAndFingerprint(
    const std::string &name, const std::string &fingerprint) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveSecuredConnectionUserByNameAndFingerprint(name, fingerprint);
}

std::optional<SecuredConnectionUserRecord>
ControllerStore::LoadActiveSecuredConnectionUserByFingerprint(
    const std::string &fingerprint) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveSecuredConnectionUserByFingerprint(fingerprint);
}

std::vector<SecuredConnectionUserRecord>
ControllerStore::LoadSecuredConnectionUsers(
    const std::optional<std::string> &search, bool include_revoked) const {
  return AuthRepository(AsSqlite(db_))
      .LoadSecuredConnectionUsers(search, include_revoked);
}

bool ControllerStore::RevokeSecuredConnectionUser(
    const std::string &user_id, const std::string &revoked_at) {
  return AuthRepository(AsSqlite(db_))
      .RevokeSecuredConnectionUser(user_id, revoked_at);
}

void ControllerStore::TouchSecuredConnectionUser(
    const std::string &user_id, const std::string &last_authorized_at) {
  AuthRepository(AsSqlite(db_))
      .TouchSecuredConnectionUser(user_id, last_authorized_at);
}

void ControllerStore::InsertSecuredConnectionSession(
    const SecuredConnectionSessionRecord &session) {
  AuthRepository(AsSqlite(db_)).InsertSecuredConnectionSession(session);
}

std::optional<SecuredConnectionSessionRecord>
ControllerStore::LoadActiveSecuredConnectionSession(
    const std::string &token_hash, const std::string &plane_name) const {
  return AuthRepository(AsSqlite(db_))
      .LoadActiveSecuredConnectionSession(token_hash, plane_name);
}

bool ControllerStore::TouchSecuredConnectionSession(
    const std::string &token_hash, const std::string &last_used_at) {
  return AuthRepository(AsSqlite(db_))
      .TouchSecuredConnectionSession(token_hash, last_used_at);
}

void ControllerStore::InsertSecuredConnectionAuthLog(
    const SecuredConnectionAuthLogRecord &log) {
  AuthRepository(AsSqlite(db_)).InsertSecuredConnectionAuthLog(log);
}

std::vector<SecuredConnectionAuthLogRecord>
ControllerStore::LoadSecuredConnectionAuthLog(
    const std::optional<std::string> &plane_name,
    const std::optional<std::string> &user_id, int limit) const {
  return AuthRepository(AsSqlite(db_))
      .LoadSecuredConnectionAuthLog(plane_name, user_id, limit);
}

void ControllerStore::UpsertModelLibraryDownloadJob(
    const ModelLibraryDownloadJobRecord &job) {
  ModelLibraryRepository(AsSqlite(db_)).UpsertModelLibraryDownloadJob(job);
}

std::optional<ModelLibraryDownloadJobRecord>
ControllerStore::LoadModelLibraryDownloadJob(const std::string &job_id) const {
  return ModelLibraryRepository(AsSqlite(db_))
      .LoadModelLibraryDownloadJob(job_id);
}

std::vector<ModelLibraryDownloadJobRecord>
ControllerStore::LoadModelLibraryDownloadJobs(
    const std::optional<std::string> &status) const {
  return ModelLibraryRepository(AsSqlite(db_))
      .LoadModelLibraryDownloadJobs(status);
}

void ControllerStore::UpsertModelTrainingRun(
    const ModelTrainingRunRecord &run) {
  ModelTrainingRepository(AsSqlite(db_)).UpsertModelTrainingRun(run);
}

std::optional<ModelTrainingRunRecord>
ControllerStore::LoadModelTrainingRun(const std::string &id) const {
  return ModelTrainingRepository(AsSqlite(db_)).LoadModelTrainingRun(id);
}

std::vector<ModelTrainingRunRecord>
ControllerStore::LoadModelTrainingRuns(bool pending_workflows_only) const {
  return ModelTrainingRepository(AsSqlite(db_))
      .LoadModelTrainingRuns(pending_workflows_only);
}

std::vector<ModelTrainingRunRecord>
ControllerStore::LoadModelTrainingRunSummaries() const {
  return ModelTrainingRepository(AsSqlite(db_)).LoadModelTrainingRunSummaries();
}

std::vector<ModelTrainingRunRecord>
ControllerStore::LoadPendingTrainingStoragePins() const {
  return ModelTrainingRepository(AsSqlite(db_))
      .LoadPendingTrainingStoragePins();
}

void ControllerStore::UpsertModelTrainingJob(
    const ModelTrainingJobRecord &job) {
  ModelTrainingRepository(AsSqlite(db_)).UpsertModelTrainingJob(job);
}

std::optional<ModelTrainingJobRecord>
ControllerStore::LoadModelTrainingJob(const std::string &job_id) const {
  return ModelTrainingRepository(AsSqlite(db_)).LoadModelTrainingJob(job_id);
}

std::vector<ModelTrainingJobRecord> ControllerStore::LoadModelTrainingJobs(
    const std::optional<std::string> &status) const {
  return ModelTrainingRepository(AsSqlite(db_)).LoadModelTrainingJobs(status);
}

void ControllerStore::SaveSkillsFactorySkill(
    const SkillsFactorySkillRecord &skill,
    const std::vector<SkillVersionRecord> &versions,
    const std::vector<SkillPackageBlob> &packages) {
  skills_factory_repository_->SaveSkill(skill, versions, packages);
}

std::optional<SkillsFactorySkillRecord>
ControllerStore::LoadSkillsFactorySkill(const std::string &skill_id) const {
  return skills_factory_repository_->LoadSkill(skill_id);
}

std::vector<SkillsFactorySkillRecord>
ControllerStore::LoadSkillsFactorySkills() const {
  return skills_factory_repository_->LoadSkills();
}

std::optional<SkillVersionRecord>
ControllerStore::LoadSkillVersion(const std::string &skill_id, int version) const {
  return skills_factory_repository_->LoadVersion(skill_id, version);
}

std::vector<SkillVersionRecord>
ControllerStore::LoadSkillVersions(const std::string &skill_id) const {
  return skills_factory_repository_->LoadVersions(skill_id);
}

std::vector<SkillVersionRecord> ControllerStore::LoadAllSkillVersions() const {
  return skills_factory_repository_->LoadAllVersions();
}

std::optional<SkillPackageBlob>
ControllerStore::LoadSkillPackage(const std::string &sha256) const {
  return skills_factory_repository_->LoadPackage(sha256);
}

std::vector<PlaneSkillCatalogRecord> ControllerStore::LoadPlaneSkillCatalog(
    const std::string& plane_name, const std::vector<std::string>& skill_ids) const {
  return skills_factory_repository_->LoadPlaneSkillCatalog(plane_name, skill_ids);
}

bool ControllerStore::DeleteSkillsFactorySkill(const std::string &skill_id) {
  return skills_factory_repository_->DeleteSkill(skill_id);
}

void ControllerStore::UpsertSkillsFactoryGroup(
    const SkillsFactoryGroupRecord &group) {
  skills_factory_repository_->UpsertSkillsFactoryGroup(group);
}

std::vector<SkillsFactoryGroupRecord>
ControllerStore::LoadSkillsFactoryGroups() const {
  return skills_factory_repository_->LoadSkillsFactoryGroups();
}

bool ControllerStore::DeleteSkillsFactoryGroup(const std::string &path) {
  return skills_factory_repository_->DeleteSkillsFactoryGroup(path);
}

void ControllerStore::UpsertPlaneSkillBinding(
    const PlaneSkillBindingRecord &binding) {
  skills_factory_repository_->UpsertPlaneSkillBinding(binding);
}

std::optional<PlaneSkillBindingRecord>
ControllerStore::LoadPlaneSkillBinding(const std::string &plane_name,
                                       const std::string &skill_id) const {
  return skills_factory_repository_->LoadPlaneSkillBinding(plane_name, skill_id);
}

std::vector<PlaneSkillBindingRecord> ControllerStore::LoadPlaneSkillBindings(
    const std::optional<std::string> &plane_name,
    const std::optional<std::string> &skill_id) const {
  return skills_factory_repository_->LoadPlaneSkillBindings(plane_name, skill_id);
}

bool ControllerStore::DeletePlaneSkillBinding(const std::string &plane_name,
                                              const std::string &skill_id) {
  return skills_factory_repository_->DeletePlaneSkillBinding(plane_name, skill_id);
}

int ControllerStore::DeletePlaneSkillBindingsForSkill(
    const std::string &skill_id) {
  return skills_factory_repository_->DeletePlaneSkillBindingsForSkill(skill_id);
}

void ControllerStore::UpsertInteractionSession(
    const InteractionSessionRecord &session) {
  InteractionRepository(AsSqlite(db_)).UpsertInteractionSession(session);
}

bool ControllerStore::UpdateInteractionSessionVersioned(
    const InteractionSessionRecord &session, int expected_version) {
  return InteractionRepository(AsSqlite(db_))
      .UpdateInteractionSessionVersioned(session, expected_version);
}

std::optional<InteractionSessionRecord>
ControllerStore::LoadInteractionSessionForOwner(
    const std::string &plane_name, const std::string &session_id,
    const std::string &owner_kind,
    const std::optional<int> &owner_user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionSessionForOwner(plane_name, session_id, owner_kind,
                                      owner_user_id);
}

std::optional<InteractionSessionRecord>
ControllerStore::LoadInteractionSessionForOwnerAnyPlane(
    const std::string &session_id, const std::string &owner_kind,
    const std::optional<int> &owner_user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionSessionForOwnerAnyPlane(session_id, owner_kind,
                                              owner_user_id);
}

std::vector<InteractionSessionRecord>
ControllerStore::LoadInteractionSessionsForUser(const std::string &plane_name,
                                                int user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionSessionsForUser(plane_name, user_id);
}

std::vector<InteractionSessionRecord> ControllerStore::LoadInteractionSessionsForOwner(
    const std::string &plane_name, const std::string &owner_kind,
    const std::optional<int> &owner_user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionSessionsForOwner(plane_name, owner_kind, owner_user_id);
}

std::vector<InteractionMessageRecord> ControllerStore::SearchInteractionMessagesForOwner(
    const std::string &plane_name, const std::string &owner_kind,
    const std::optional<int> &owner_user_id, const std::string &query,
    int limit) const {
  return InteractionRepository(AsSqlite(db_))
      .SearchInteractionMessagesForOwner(plane_name, owner_kind, owner_user_id, query, limit);
}

void ControllerStore::UpsertInteractionSubjectBinding(
    const std::string &plane_name, const std::string &service_account_id,
    const std::string &subject_hash) {
  InteractionRepository(AsSqlite(db_)).UpsertInteractionSubjectBinding(
      plane_name, service_account_id, subject_hash);
}

bool ControllerStore::HasInteractionSubjectBinding(
    const std::string &plane_name, const std::string &service_account_id,
    const std::string &subject_hash) const {
  return InteractionRepository(AsSqlite(db_)).HasInteractionSubjectBinding(
      plane_name, service_account_id, subject_hash);
}

std::vector<InteractionSessionRecord>
ControllerStore::LoadArchiveEligibleInteractionSessions(
    const std::string &cutoff_timestamp, int limit,
    const std::string &after_last_used_at, const std::string &after_session_id) const {
  return InteractionRepository(AsSqlite(db_)).LoadArchiveEligibleInteractionSessions(
      cutoff_timestamp, limit, after_last_used_at, after_session_id);
}

void ControllerStore::ReplaceInteractionMessages(
    const std::string &session_id,
    const std::vector<InteractionMessageRecord> &messages) {
  InteractionRepository(AsSqlite(db_))
      .ReplaceInteractionMessages(session_id, messages);
}

std::vector<InteractionMessageRecord>
ControllerStore::LoadInteractionMessages(const std::string &session_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionMessages(session_id);
}

void ControllerStore::ReplaceInteractionSummaries(
    const std::string &session_id,
    const std::vector<InteractionSummaryRecord> &summaries) {
  InteractionRepository(AsSqlite(db_))
      .ReplaceInteractionSummaries(session_id, summaries);
}

std::vector<InteractionSummaryRecord>
ControllerStore::LoadInteractionSummaries(const std::string &session_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionSummaries(session_id);
}

void ControllerStore::UpsertInteractionArchive(
    const InteractionArchiveRecord &archive) {
  InteractionRepository(AsSqlite(db_)).UpsertInteractionArchive(archive);
}

std::optional<InteractionArchiveRecord>
ControllerStore::LoadInteractionArchiveForOwner(
    const std::string &plane_name, const std::string &session_id,
    const std::string &owner_kind,
    const std::optional<int> &owner_user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .LoadInteractionArchiveForOwner(plane_name, session_id, owner_kind,
                                      owner_user_id);
}

bool ControllerStore::DeleteInteractionSessionForOwner(
    const std::string &plane_name, const std::string &session_id,
    const std::string &owner_kind, const std::optional<int> &owner_user_id) {
  return InteractionRepository(AsSqlite(db_))
      .DeleteInteractionSessionForOwner(plane_name, session_id, owner_kind,
                                        owner_user_id);
}

InteractionOwnerDataCounts ControllerStore::CountInteractionDataForOwner(
    const std::string &plane_name, const std::string &owner_kind,
    const std::optional<int> &owner_user_id) const {
  return InteractionRepository(AsSqlite(db_))
      .CountInteractionDataForOwner(plane_name, owner_kind, owner_user_id);
}

std::unique_ptr<InteractionOwnerRemoval>
ControllerStore::BeginInteractionOwnerRemoval(
    const std::string &plane_name, const std::string &owner_kind,
    const std::optional<int> &owner_user_id, int expected_sessions) {
  return std::make_unique<InteractionOwnerRemoval>(
      AsSqlite(db_), plane_name, owner_kind, owner_user_id, expected_sessions);
}

int ControllerStore::UpgradeStoredNodeRoles() {
  SqliteStatement statement(AsSqlite(db_),
                            "UPDATE registered_hosts SET derived_role='compute' "
                            "WHERE derived_role='worker'");
  statement.StepDone();
  return sqlite3_changes(AsSqlite(db_));
}

int ControllerStore::UpgradeStoredPlacement() {
  return StoredPlacementUpgrade(AsSqlite(db_)).Run();
}

std::unique_ptr<StoreTransaction> ControllerStore::BeginTransaction() {
  return std::make_unique<StoreTransaction>(AsSqlite(db_));
}

std::optional<std::string>
ControllerStore::LoadControllerSetting(const std::string &setting_key) const {
  return ControllerSettingsRepository(AsSqlite(db_)).LoadSetting(setting_key);
}

void ControllerStore::UpsertControllerSetting(
    const std::string &setting_key, const std::string &setting_value) {
  ControllerSettingsRepository(AsSqlite(db_))
      .UpsertSetting(setting_key, setting_value);
}

void ControllerStore::SaveRetention(const RetentionSettings &settings) {
  RetentionRepository(AsSqlite(db_)).Save(settings);
}

bool ControllerStore::DeleteControllerSetting(const std::string &setting_key) {
  return ControllerSettingsRepository(AsSqlite(db_)).DeleteSetting(setting_key);
}

std::optional<std::string>
ControllerStore::LoadPlaneRuntimeToken(const std::string &plane_name) const {
  auto token = ControllerSettingsRepository(AsSqlite(db_))
                   .LoadSetting(PlaneRuntimeTokenSettingKey(plane_name));
  if (!token.has_value() || token->empty()) {
    return std::nullopt;
  }
  return token;
}

std::string ControllerStore::LoadOrCreatePlaneRuntimeToken(
    const std::string &plane_name) {
  if (plane_name.empty()) {
    throw std::invalid_argument("plane runtime token requires a plane name");
  }
  const std::string setting_key = PlaneRuntimeTokenSettingKey(plane_name);
  Exec(AsSqlite(db_), "BEGIN IMMEDIATE TRANSACTION;");
  try {
    auto token = ControllerSettingsRepository(AsSqlite(db_))
                     .LoadSetting(setting_key);
    if (!token.has_value() || token->empty()) {
      token = NewPlaneRuntimeToken();
      ControllerSettingsRepository(AsSqlite(db_))
          .UpsertSetting(setting_key, *token);
    }
    Exec(AsSqlite(db_), "COMMIT;");
    return *token;
  } catch (...) {
    Exec(AsSqlite(db_), "ROLLBACK;");
    throw;
  }
}

std::optional<std::string> ControllerStore::LoadKnowledgeOwnerSecret() const {
  auto secret = ControllerSettingsRepository(AsSqlite(db_)).LoadSetting(kKnowledgeOwnerSecretKey);
  if (!secret.has_value() || secret->empty()) return std::nullopt;
  return secret;
}

std::string ControllerStore::LoadOrCreateKnowledgeOwnerSecret() {
  Exec(AsSqlite(db_), "BEGIN IMMEDIATE TRANSACTION;");
  try {
    auto secret =
        ControllerSettingsRepository(AsSqlite(db_)).LoadSetting(kKnowledgeOwnerSecretKey);
    if (!secret.has_value() || secret->empty()) {
      secret = ComputeSha256Hex(RandomTokenBase64(48));
      ControllerSettingsRepository(AsSqlite(db_)).UpsertSetting(kKnowledgeOwnerSecretKey, *secret);
    }
    Exec(AsSqlite(db_), "COMMIT;");
    return *secret;
  } catch (...) {
    Exec(AsSqlite(db_), "ROLLBACK;");
    throw;
  }
}

std::string ControllerStore::RotatePlaneRuntimeToken(
    const std::string &plane_name) {
  if (plane_name.empty()) {
    throw std::invalid_argument("plane runtime token requires a plane name");
  }
  const std::string token = NewPlaneRuntimeToken();
  UpsertControllerSetting(PlaneRuntimeTokenSettingKey(plane_name), token);
  return token;
}

bool ControllerStore::DeleteModelLibraryDownloadJob(const std::string &job_id) {
  return ModelLibraryRepository(AsSqlite(db_))
      .DeleteModelLibraryDownloadJob(job_id);
}

bool ControllerStore::DeleteModelTrainingJob(const std::string &job_id) {
  return ModelTrainingRepository(AsSqlite(db_)).DeleteModelTrainingJob(job_id);
}

void ControllerStore::SaveModelTrainingJobOwner(const std::string &job_id,
                                                int owner_user_id) {
  ModelTrainingRepository(AsSqlite(db_))
      .SaveModelTrainingJobOwner(job_id, owner_user_id);
}

int ControllerStore::LoadModelTrainingJobOwner(const std::string &job_id) const {
  return ModelTrainingRepository(AsSqlite(db_)).LoadModelTrainingJobOwner(job_id);
}

bool ControllerStore::UpdatePlaneState(const std::string &plane_name,
                                       const std::string &state) {
  return PlaneRepository(AsSqlite(db_)).UpdatePlaneState(plane_name, state);
}

bool ControllerStore::UpdatePlaneAppliedGeneration(
    const std::string &plane_name, int applied_generation) {
  return PlaneRepository(AsSqlite(db_))
      .UpdatePlaneAppliedGeneration(plane_name, applied_generation);
}

bool ControllerStore::UpdatePlaneArtifactsRoot(
    const std::string &plane_name, const std::string &artifacts_root) {
  return PlaneRepository(AsSqlite(db_))
      .UpdatePlaneArtifactsRoot(plane_name, artifacts_root);
}

void ControllerStore::DeletePlane(const std::string &plane_name) {
  const auto transaction = BeginTransaction();
  PlaneRepository(AsSqlite(db_)).DeletePlane(plane_name);
  DeletePlaneTokens(plane_name, "plane-deletion");
  transaction->Commit();
}

void ControllerStore::DeletePlaneTokens(const std::string &plane_name,
                                        const std::string &origin) {
  DeleteControllerSetting(PlaneRuntimeTokenSettingKey(plane_name));
  for (const auto &service : ControllerSettingsRepository(AsSqlite(db_))
                                 .DeleteSettingsWithPrefix(PlaneServiceTokenPrefix(plane_name))) {
    const nlohmann::json detail{{"plane", plane_name}, {"service", service}};
    InsertAuthAuditEvent({0, "plane_service_token.revoke", "success", 0, "", origin,
                          detail.dump(), ""});
  }
}

std::string ControllerStore::PlaneServiceTokenPrefix(const std::string &plane_name) {
  return "plane_service_token:" + plane_name + ":";
}

int ControllerStore::SupersedeHostAssignmentsForPlane(
    const std::string &plane_name, const std::string &status_message) {
  return AssignmentRepository(AsSqlite(db_))
      .SupersedeHostAssignmentsForPlane(plane_name, status_message);
}

void ControllerStore::UpsertNodeAvailabilityOverride(
    const NodeAvailabilityOverride &availability_override) {
  NodeAvailabilityRepository(AsSqlite(db_))
      .UpsertNodeAvailabilityOverride(availability_override);
}

std::optional<NodeAvailabilityOverride>
ControllerStore::LoadNodeAvailabilityOverride(
    const std::string &node_name) const {
  return NodeAvailabilityRepository(AsSqlite(db_))
      .LoadNodeAvailabilityOverride(node_name);
}

std::vector<NodeAvailabilityOverride>
ControllerStore::LoadNodeAvailabilityOverrides(
    const std::optional<std::string> &node_name) const {
  return NodeAvailabilityRepository(AsSqlite(db_))
      .LoadNodeAvailabilityOverrides(node_name);
}

void ControllerStore::UpsertDiskRuntimeState(
    const DiskRuntimeState &runtime_state) {
  DiskRuntimeRepository(AsSqlite(db_)).UpsertDiskRuntimeState(runtime_state);
}

std::optional<DiskRuntimeState>
ControllerStore::LoadDiskRuntimeState(const std::string &disk_name,
                                      const std::string &node_name) const {
  return DiskRuntimeRepository(AsSqlite(db_))
      .LoadDiskRuntimeState(disk_name, node_name);
}

std::vector<DiskRuntimeState> ControllerStore::LoadDiskRuntimeStates(
    const std::optional<std::string> &plane_name,
    const std::optional<std::string> &node_name) const {
  return DiskRuntimeRepository(AsSqlite(db_))
      .LoadDiskRuntimeStates(plane_name, node_name);
}

void ControllerStore::ReplaceRolloutActions(
    const std::string &plane_name, int desired_generation,
    const std::vector<SchedulerRolloutAction> &actions) {
  SchedulerRepository(AsSqlite(db_))
      .ReplaceRolloutActions(plane_name, desired_generation, actions);
}

std::vector<RolloutActionRecord> ControllerStore::LoadRolloutActions(
    const std::optional<std::string> &plane_name,
    const std::optional<std::string> &target_node_name,
    const std::optional<RolloutActionStatus> &status) const {
  return SchedulerRepository(AsSqlite(db_))
      .LoadRolloutActions(plane_name, target_node_name, status);
}

bool ControllerStore::UpdateRolloutActionStatus(
    int action_id, RolloutActionStatus status,
    const std::string &status_message) {
  return SchedulerRepository(AsSqlite(db_))
      .UpdateRolloutActionStatus(action_id, status, status_message);
}

void ControllerStore::UpsertHostObservation(
    const HostObservation &observation) {
  ObservationRepository(AsSqlite(db_)).UpsertHostObservation(observation);
}

std::optional<HostObservation>
ControllerStore::LoadHostObservation(const std::string &node_name) const {
  return ObservationRepository(AsSqlite(db_)).LoadHostObservation(node_name);
}

std::vector<HostObservation> ControllerStore::LoadHostObservations(
    const std::optional<std::string> &node_name,
    const std::optional<std::string> &plane_name) const {
  return ObservationRepository(AsSqlite(db_))
      .LoadHostObservations(node_name, plane_name);
}

void ControllerStore::SaveNetworkSnapshot(const NetworkSnapshot &snapshot) {
  NetworkSnapshotRepository(AsSqlite(db_)).SaveNetworkSnapshot(snapshot);
}

void ControllerStore::SaveLatestNetworkSnapshot(
    const NetworkSnapshot &snapshot) {
  NetworkSnapshotRepository(AsSqlite(db_)).SaveLatestNetworkSnapshot(snapshot);
}

std::optional<NetworkSnapshot>
ControllerStore::LoadLatestNetworkSnapshot() const {
  return NetworkSnapshotRepository(AsSqlite(db_)).LoadLatestNetworkSnapshot();
}

void ControllerStore::AppendEvent(const EventRecord &event) {
  EventRepository(AsSqlite(db_)).AppendEvent(event);
}

std::vector<EventRecord>
ControllerStore::LoadEvents(const std::optional<std::string> &plane_name,
                            const std::optional<std::string> &node_name,
                            const std::optional<std::string> &worker_name,
                            const std::optional<std::string> &category,
                            int limit, const std::optional<int> &since_id,
                            bool ascending) const {
  return EventRepository(AsSqlite(db_))
      .LoadEvents(plane_name, node_name, worker_name, category, limit, since_id,
                  ascending);
}

void ControllerStore::UpsertSchedulerPlaneRuntime(
    const SchedulerPlaneRuntime &runtime) {
  SchedulerRepository(AsSqlite(db_)).UpsertSchedulerPlaneRuntime(runtime);
}

std::optional<SchedulerPlaneRuntime> ControllerStore::LoadSchedulerPlaneRuntime(
    const std::string &plane_name) const {
  return SchedulerRepository(AsSqlite(db_))
      .LoadSchedulerPlaneRuntime(plane_name);
}

void ControllerStore::ClearSchedulerPlaneRuntime(
    const std::string &plane_name) {
  SchedulerRepository(AsSqlite(db_)).ClearSchedulerPlaneRuntime(plane_name);
}

void ControllerStore::UpsertSchedulerWorkerRuntime(
    const SchedulerWorkerRuntime &runtime) {
  SchedulerRepository(AsSqlite(db_)).UpsertSchedulerWorkerRuntime(runtime);
}

std::optional<SchedulerWorkerRuntime>
ControllerStore::LoadSchedulerWorkerRuntime(
    const std::string &worker_name) const {
  return SchedulerRepository(AsSqlite(db_))
      .LoadSchedulerWorkerRuntime(worker_name);
}

std::vector<SchedulerWorkerRuntime>
ControllerStore::LoadSchedulerWorkerRuntimes(
    const std::optional<std::string> &plane_name) const {
  return SchedulerRepository(AsSqlite(db_))
      .LoadSchedulerWorkerRuntimes(plane_name);
}

void ControllerStore::UpsertSchedulerNodeRuntime(
    const SchedulerNodeRuntime &runtime) {
  SchedulerRepository(AsSqlite(db_)).UpsertSchedulerNodeRuntime(runtime);
}

std::optional<SchedulerNodeRuntime>
ControllerStore::LoadSchedulerNodeRuntime(const std::string &node_name) const {
  return SchedulerRepository(AsSqlite(db_)).LoadSchedulerNodeRuntime(node_name);
}

std::vector<SchedulerNodeRuntime> ControllerStore::LoadSchedulerNodeRuntimes(
    const std::optional<std::string> &plane_name) const {
  return SchedulerRepository(AsSqlite(db_))
      .LoadSchedulerNodeRuntimes(plane_name);
}

void ControllerStore::ReplaceHostAssignments(
    const std::vector<HostAssignment> &assignments) {
  AssignmentRepository(AsSqlite(db_)).ReplaceHostAssignments(
      WithPlaneRuntimeTokens(this, assignments));
}

int ControllerStore::EnsureHostAssignment(const HostAssignment& assignment) {
  return AssignmentRepository(AsSqlite(db_)).EnsureHostAssignment(assignment);
}

void ControllerStore::EnqueueHostAssignments(
    const std::vector<HostAssignment> &assignments,
    const std::string &supersede_reason) {
  AssignmentRepository(AsSqlite(db_))
      .EnqueueHostAssignments(
          WithPlaneRuntimeTokens(this, assignments),
          supersede_reason);
}

std::optional<HostAssignment>
ControllerStore::LoadHostAssignment(int assignment_id) const {
  return AssignmentRepository(AsSqlite(db_)).LoadHostAssignment(assignment_id);
}

std::optional<HostAssignment> ControllerStore::LoadActiveTransferAssignment(
    const std::string& node_name, int assignment_id, int* cache_seconds) const {
  return AssignmentRepository(AsSqlite(db_))
      .LoadActiveTransferAssignment(node_name, assignment_id, cache_seconds);
}

std::vector<HostAssignment> ControllerStore::LoadHostAssignments(
    const std::optional<std::string> &node_name,
    const std::optional<HostAssignmentStatus> &status,
    const std::optional<std::string> &plane_name) const {
  return AssignmentRepository(AsSqlite(db_))
      .LoadHostAssignments(node_name, status, plane_name);
}

std::optional<HostAssignment>
ControllerStore::ClaimNextHostAssignment(const std::string &node_name,
                                         bool control_only,
                                         bool workspace_release_allowed,
                                         const std::string &busy_plane,
                                         bool download_allowed) {
  return AssignmentRepository(AsSqlite(db_))
      .ClaimNextHostAssignment(node_name, control_only,
                               workspace_release_allowed, busy_plane,
                               download_allowed);
}

bool ControllerStore::UpdateHostAssignmentProgress(
    int assignment_id, const std::string &progress_json) {
  return AssignmentRepository(AsSqlite(db_))
      .UpdateHostAssignmentProgress(assignment_id, progress_json);
}

bool ControllerStore::RenewHostAssignmentLease(int assignment_id) {
  return AssignmentRepository(AsSqlite(db_)).RenewHostAssignmentLease(assignment_id);
}

bool ControllerStore::TransitionClaimedHostAssignment(
    int assignment_id, HostAssignmentStatus status,
    const std::string &status_message) {
  return AssignmentRepository(AsSqlite(db_))
      .TransitionClaimedHostAssignment(assignment_id, status, status_message);
}

bool ControllerStore::CompactCompletedProxyAssignmentPayload(
    int assignment_id) {
  return AssignmentRepository(AsSqlite(db_))
      .CompactCompletedProxyAssignmentPayload(assignment_id);
}

void ControllerStore::AbandonProxyAssignment(int assignment_id,
                                             const std::string &reason) {
  AssignmentRepository(AsSqlite(db_)).AbandonProxyAssignment(assignment_id, reason);
}

bool ControllerStore::RetryFailedHostAssignment(
    int assignment_id, const std::string &status_message,
    const std::optional<std::string> &desired_state_json) {
  return AssignmentRepository(AsSqlite(db_))
      .RetryFailedHostAssignment(assignment_id, status_message,
                                 desired_state_json);
}

void ControllerStore::UpdateHostAssignmentStatus(
    int assignment_id, HostAssignmentStatus status,
    const std::string &status_message) {
  AssignmentRepository(AsSqlite(db_))
      .UpdateHostAssignmentStatus(assignment_id, status, status_message);
}

std::optional<UserRecord> ControllerStore::LoadPlaneOwnerUser(
  const std::string &plane_name) const {
  // Find owner_user_id linked to the plane via interaction sessions or service accounts
  SqliteStatement statement(
    AsSqlite(db_),
    "SELECT owner_user_id FROM interaction_sessions "
    "WHERE plane_name = ?1 AND owner_user_id IS NOT NULL "
    "UNION "
    "SELECT owner_user_id FROM service_accounts "
    "WHERE plane_name = ?1 AND owner_user_id IS NOT NULL "
    "LIMIT 1;");
  statement.BindText(1, plane_name);

  if (!statement.StepRow()) {
    return std::nullopt;
  }

  const int user_id = sqlite3_column_int(statement.raw(), 0);
  return LoadUserById(user_id);
}

const std::string &ControllerStore::db_path() const { return db_path_; }

} // namespace naim
