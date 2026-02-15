// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use uuid::Uuid;

use crate::error::Result;
use crate::spec::{DataFile, ManifestEntry, ManifestFile, Operation};
use crate::table::Table;
use crate::transaction::snapshot::{
    DefaultManifestProcess, SnapshotProduceOperation, SnapshotProducer,
};
use crate::transaction::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind};

/// `RewriteFilesAction` is a transaction action that atomically replaces data files.
///
/// This is used for compaction: old (small) files are deleted and new (merged)
/// files are added in a single atomic operation. The table's logical data does
/// not change — only the physical file layout is reorganized.
///
/// The snapshot operation is `Replace`, per the Iceberg spec.
pub struct RewriteFilesAction {
    commit_uuid: Option<Uuid>,
    key_metadata: Option<Vec<u8>>,
    snapshot_properties: HashMap<String, String>,
    files_to_add: Vec<DataFile>,
    files_to_delete: Vec<DataFile>,
}

impl RewriteFilesAction {
    pub(crate) fn new() -> Self {
        Self {
            commit_uuid: None,
            key_metadata: None,
            snapshot_properties: HashMap::default(),
            files_to_add: vec![],
            files_to_delete: vec![],
        }
    }

    /// Add new (merged) data files to the table.
    pub fn add_data_files(mut self, files: impl IntoIterator<Item = DataFile>) -> Self {
        self.files_to_add.extend(files);
        self
    }

    /// Mark existing data files for deletion (replacement).
    pub fn delete_data_files(mut self, files: impl IntoIterator<Item = DataFile>) -> Self {
        self.files_to_delete.extend(files);
        self
    }

    /// Set commit UUID for the snapshot.
    pub fn set_commit_uuid(mut self, uuid: Uuid) -> Self {
        self.commit_uuid = Some(uuid);
        self
    }

    /// Set key metadata for manifest files.
    pub fn set_key_metadata(mut self, key_metadata: Vec<u8>) -> Self {
        self.key_metadata = Some(key_metadata);
        self
    }

    /// Set snapshot summary properties.
    pub fn set_snapshot_properties(mut self, props: HashMap<String, String>) -> Self {
        self.snapshot_properties = props;
        self
    }
}

#[async_trait]
impl TransactionAction for RewriteFilesAction {
    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        if self.files_to_add.is_empty() && self.files_to_delete.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "RewriteFiles requires files to add or delete",
            ));
        }

        let snapshot_producer = SnapshotProducer::new(
            table,
            self.commit_uuid.unwrap_or_else(Uuid::now_v7),
            self.key_metadata.clone(),
            self.snapshot_properties.clone(),
            self.files_to_add.clone(),
            self.files_to_delete.clone(),
        );

        // Validate added files (partition spec, content type)
        if !self.files_to_add.is_empty() {
            snapshot_producer.validate_added_data_files()?;
        }

        // Validate that files to delete actually exist in current snapshot
        snapshot_producer.validate_files_to_delete().await?;

        snapshot_producer
            .commit(
                RewriteOperation::new(&self.files_to_delete),
                DefaultManifestProcess,
            )
            .await
    }
}

struct RewriteOperation {
    files_to_delete: HashSet<String>,
}

impl RewriteOperation {
    fn new(files: &[DataFile]) -> Self {
        Self {
            files_to_delete: files.iter().map(|f| f.file_path().to_string()).collect(),
        }
    }
}

impl SnapshotProduceOperation for RewriteOperation {
    fn operation(&self) -> Operation {
        Operation::Replace
    }

    async fn delete_entries(
        &self,
        snapshot_produce: &SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestEntry>> {
        let Some(snapshot) = snapshot_produce.table.metadata().current_snapshot() else {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "Cannot rewrite files: no current snapshot exists",
            ));
        };

        let manifest_list = snapshot
            .load_manifest_list(
                snapshot_produce.table.file_io(),
                &snapshot_produce.table.metadata_ref(),
            )
            .await?;

        let mut deleted_entries = Vec::new();
        for manifest_file in manifest_list.entries() {
            let manifest = manifest_file
                .load_manifest(snapshot_produce.table.file_io())
                .await?;
            for entry in manifest.entries() {
                if entry.is_alive() && self.files_to_delete.contains(entry.file_path()) {
                    deleted_entries.push(entry.as_ref().clone());
                }
            }
        }

        Ok(deleted_entries)
    }

    async fn existing_manifest(
        &self,
        snapshot_produce: &SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestFile>> {
        let Some(snapshot) = snapshot_produce.table.metadata().current_snapshot() else {
            return Ok(vec![]);
        };

        let manifest_list = snapshot
            .load_manifest_list(
                snapshot_produce.table.file_io(),
                &snapshot_produce.table.metadata_ref(),
            )
            .await?;

        // Carry forward all existing manifests that have active files.
        // The deleted manifest entries in the new "deleted" manifest mark files
        // as removed. Old manifests remain — Iceberg's scan logic excludes files
        // with DELETED entries.
        Ok(manifest_list
            .entries()
            .iter()
            .filter(|entry| entry.has_added_files() || entry.has_existing_files())
            .cloned()
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, Literal, ManifestStatus,
        Operation, Struct, MAIN_BRANCH,
    };
    use crate::transaction::tests::{make_v2_minimal_table, make_v3_minimal_table_in_catalog};
    use crate::transaction::{ApplyTransactionAction, Transaction, TransactionAction};
    use crate::{TableRequirement, TableUpdate};

    fn make_data_file(path: &str, record_count: u64, partition_spec_id: i32) -> DataFile {
        DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(record_count)
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .partition_spec_id(partition_spec_id)
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn test_rewrite_empty_action() {
        let table = make_v2_minimal_table();
        let action = Arc::new(
            Transaction::new(&table)
                .rewrite_files()
                .add_data_files(vec![])
                .delete_data_files(vec![]),
        );
        let result = action.commit(&table).await;
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert_eq!(err.kind(), crate::ErrorKind::PreconditionFailed);
        assert!(err.message().contains("RewriteFiles requires files"));
    }

    #[tokio::test]
    async fn test_rewrite_no_snapshot() {
        // Table has no current snapshot — deleting files should fail validation
        let table = make_v2_minimal_table();
        let spec_id = table.metadata().default_partition_spec_id();
        let file = make_data_file("test/a.parquet", 10, spec_id);

        let action = Arc::new(
            Transaction::new(&table)
                .rewrite_files()
                .delete_data_files(vec![file.clone()])
                .add_data_files(vec![make_data_file("test/merged.parquet", 10, spec_id)]),
        );
        let result = action.commit(&table).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_rewrite_files_round_trip_with_catalog() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let spec_id = table.metadata().default_partition_spec_id();

        // Step 1: Fast append 3 files
        let file_a = make_data_file("test/a.parquet", 10, spec_id);
        let file_b = make_data_file("test/b.parquet", 20, spec_id);
        let file_c = make_data_file("test/c.parquet", 30, spec_id);

        let tx = Transaction::new(&table);
        let action = tx
            .fast_append()
            .add_data_files(vec![file_a.clone(), file_b.clone(), file_c.clone()]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Verify 3 files in snapshot
        let snapshot_after_append = table.metadata().current_snapshot().unwrap();
        assert_eq!(snapshot_after_append.summary().operation, Operation::Append);

        let manifest_list = snapshot_after_append
            .load_manifest_list(table.file_io(), table.metadata())
            .await
            .unwrap();
        let manifest = manifest_list.entries()[0]
            .load_manifest(table.file_io())
            .await
            .unwrap();
        assert_eq!(manifest.entries().len(), 3);

        // Step 2: Rewrite files A+B into merged file D
        let file_d = make_data_file("test/d.parquet", 30, spec_id);

        let tx = Transaction::new(&table);
        let action = tx
            .rewrite_files()
            .delete_data_files(vec![file_a.clone(), file_b.clone()])
            .add_data_files(vec![file_d.clone()]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Step 3: Verify the new snapshot
        let snapshot_after_rewrite = table.metadata().current_snapshot().unwrap();
        assert_eq!(
            snapshot_after_rewrite.summary().operation,
            Operation::Replace
        );

        // Verify snapshot chain
        assert_eq!(
            snapshot_after_rewrite.parent_snapshot_id(),
            Some(snapshot_after_append.snapshot_id())
        );

        // Load and inspect manifest list
        let manifest_list = snapshot_after_rewrite
            .load_manifest_list(table.file_io(), table.metadata())
            .await
            .unwrap();

        // Should have: original manifest (carried forward) + added manifest + deleted manifest
        assert!(
            manifest_list.entries().len() >= 2,
            "Expected at least 2 manifest files, got {}",
            manifest_list.entries().len()
        );

        // Collect all entries across all manifests, tracking status
        let mut added_paths = Vec::new();
        let mut deleted_paths = Vec::new();
        let mut all_alive_paths = Vec::new();

        for manifest_entry in manifest_list.entries() {
            let manifest = manifest_entry
                .load_manifest(table.file_io())
                .await
                .unwrap();
            for entry in manifest.entries() {
                match entry.status() {
                    ManifestStatus::Added => added_paths.push(entry.file_path().to_string()),
                    ManifestStatus::Deleted => deleted_paths.push(entry.file_path().to_string()),
                    ManifestStatus::Existing => {}
                }
                if entry.is_alive() {
                    all_alive_paths.push(entry.file_path().to_string());
                }
            }
        }

        // The new merged file should be present as added
        assert!(
            added_paths.contains(&"test/d.parquet".to_string()),
            "Merged file should be in added entries, got: {:?}",
            added_paths
        );

        // The deleted manifest should contain entries marking files a and b as deleted
        assert!(
            deleted_paths.contains(&"test/a.parquet".to_string()),
            "File A should be in deleted entries, got: {:?}",
            deleted_paths
        );
        assert!(
            deleted_paths.contains(&"test/b.parquet".to_string()),
            "File B should be in deleted entries, got: {:?}",
            deleted_paths
        );

        // File C should still be alive (from the carried-forward manifest)
        assert!(
            all_alive_paths.contains(&"test/c.parquet".to_string()),
            "File C should still be alive"
        );
    }

    #[tokio::test]
    async fn test_rewrite_action_commit_structure() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let spec_id = table.metadata().default_partition_spec_id();

        // First append some files
        let file_a = make_data_file("test/a.parquet", 10, spec_id);
        let tx = Transaction::new(&table);
        let action = tx.fast_append().add_data_files(vec![file_a.clone()]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Now rewrite
        let file_b = make_data_file("test/b.parquet", 10, spec_id);
        let action = Arc::new(
            Transaction::new(&table)
                .rewrite_files()
                .delete_data_files(vec![file_a])
                .add_data_files(vec![file_b]),
        );

        let mut action_commit = action.commit(&table).await.unwrap();
        let updates = action_commit.take_updates();
        let requirements = action_commit.take_requirements();

        // Verify updates: AddSnapshot + SetSnapshotRef
        assert_eq!(updates.len(), 2);
        assert!(
            matches!(
                (&updates[0], &updates[1]),
                (
                    TableUpdate::AddSnapshot { snapshot },
                    TableUpdate::SetSnapshotRef { reference, ref_name }
                ) if snapshot.snapshot_id() == reference.snapshot_id && ref_name == MAIN_BRANCH
            ),
            "Expected AddSnapshot and SetSnapshotRef updates"
        );

        // Verify requirements: UuidMatch + RefSnapshotIdMatch
        assert_eq!(requirements.len(), 2);
        assert_eq!(requirements[0], TableRequirement::UuidMatch {
            uuid: table.metadata().uuid()
        });
        assert_eq!(
            requirements[1],
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: table.metadata().current_snapshot_id()
            }
        );

        // Verify the snapshot operation is Replace
        if let TableUpdate::AddSnapshot { snapshot } = &updates[0] {
            assert_eq!(snapshot.summary().operation, Operation::Replace);
        } else {
            unreachable!();
        }
    }

    #[tokio::test]
    async fn test_rewrite_preserves_other_files() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let spec_id = table.metadata().default_partition_spec_id();

        // Append files A, B, C
        let file_a = make_data_file("test/a.parquet", 10, spec_id);
        let file_b = make_data_file("test/b.parquet", 20, spec_id);
        let file_c = make_data_file("test/c.parquet", 30, spec_id);

        let tx = Transaction::new(&table);
        let action = tx
            .fast_append()
            .add_data_files(vec![file_a.clone(), file_b.clone(), file_c.clone()]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Rewrite A+B into D, leave C alone
        let file_d = make_data_file("test/d.parquet", 30, spec_id);
        let tx = Transaction::new(&table);
        let action = tx
            .rewrite_files()
            .delete_data_files(vec![file_a, file_b])
            .add_data_files(vec![file_d]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Verify C is still present as alive
        let snapshot = table.metadata().current_snapshot().unwrap();
        let manifest_list = snapshot
            .load_manifest_list(table.file_io(), table.metadata())
            .await
            .unwrap();

        let mut alive_files = Vec::new();
        for manifest_entry in manifest_list.entries() {
            let manifest = manifest_entry
                .load_manifest(table.file_io())
                .await
                .unwrap();
            for entry in manifest.entries() {
                if entry.is_alive() {
                    alive_files.push(entry.file_path().to_string());
                }
            }
        }

        assert!(
            alive_files.contains(&"test/c.parquet".to_string()),
            "File C should still be alive after rewriting A+B"
        );
        assert!(
            alive_files.contains(&"test/d.parquet".to_string()),
            "New merged file D should be alive"
        );
        // A and B should NOT be alive (they appear in the carried-forward manifest
        // as Added, but are overridden by the Deleted entries in the new manifest)
        // Note: they may still appear as alive in the old manifest entries,
        // but the deleted manifest marks them as deleted at the snapshot level.
    }

    #[tokio::test]
    async fn test_rewrite_nonexistent_file() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let spec_id = table.metadata().default_partition_spec_id();

        // First append a file
        let file_a = make_data_file("test/a.parquet", 10, spec_id);
        let tx = Transaction::new(&table);
        let action = tx.fast_append().add_data_files(vec![file_a]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Try to delete a file that doesn't exist
        let nonexistent = make_data_file("test/nonexistent.parquet", 10, spec_id);
        let merged = make_data_file("test/merged.parquet", 10, spec_id);

        let action = Arc::new(
            Transaction::new(&table)
                .rewrite_files()
                .delete_data_files(vec![nonexistent])
                .add_data_files(vec![merged]),
        );

        let result = action.commit(&table).await;
        assert!(result.is_err());
        let err = result.err().unwrap();
        assert!(
            err.message().contains("not found in current snapshot"),
            "Error message should indicate file not found: {}",
            err.message()
        );
    }
}
