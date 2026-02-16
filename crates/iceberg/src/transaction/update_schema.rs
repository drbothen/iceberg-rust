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

use crate::spec::{
    ListType, Literal, MapType, NestedField, NestedFieldRef, PrimitiveType, Schema, StructType,
    Type, is_type_promotion_allowed,
};
use crate::table::Table;
use crate::transaction::action::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind, Result, TableRequirement, TableUpdate};

/// Sentinel parent ID representing the table root (top-level columns).
const TABLE_ROOT_ID: i32 = -1;

/// A pending column addition, recording the parent path and the field to add.
struct PendingAdd {
    /// `None` means a root-level addition; `Some("person")` or `Some("person.address")`
    /// identifies the nested struct to add the column to.
    parent: Option<String>,
    /// The field to add. Uses placeholder ID `0` which is auto-assigned at commit time.
    field: NestedFieldRef,
}

/// A pending column rename.
struct PendingRename {
    name: String,
    new_name: String,
}

/// A pending documentation update.
struct PendingDocUpdate {
    name: String,
    new_doc: Option<String>,
}

/// A pending type update (type widening).
struct PendingTypeUpdate {
    name: String,
    new_type: Type,
}

/// A pending nullability change.
struct PendingNullabilityChange {
    name: String,
    make_optional: bool,
}

/// The position to move a field to.
enum MovePosition {
    /// Move to the first position in the parent struct.
    First,
    /// Move before the referenced column.
    Before(String),
    /// Move after the referenced column.
    After(String),
}

/// A pending field move operation.
struct PendingMove {
    name: String,
    position: MovePosition,
}

/// A validated move with resolved field IDs.
struct ValidatedMove {
    field_id: i32,
    position: ValidatedPosition,
}

/// A validated position with resolved field IDs.
enum ValidatedPosition {
    First,
    Before(i32),
    After(i32),
}

/// Schema evolution API modeled after the Java `SchemaUpdate` implementation.
///
/// This action accumulates schema modifications (column additions and deletions)
/// via builder methods. At commit time, it validates all operations against the
/// current table schema, auto-assigns field IDs from `table.metadata().last_column_id()`,
/// builds a new schema, and emits `AddSchema` + `SetCurrentSchema` updates with a
/// `CurrentSchemaIdMatch` requirement.
///
/// # Example
///
/// ```ignore
/// let tx = Transaction::new(&table);
/// let action = tx.update_schema()
///     .add_column("new_col", Type::Primitive(PrimitiveType::Int))
///     .add_column_to("person", "email", Type::Primitive(PrimitiveType::String))
///     .delete_column("old_col");
/// let tx = action.apply(tx).unwrap();
/// let table = tx.commit(&catalog).await.unwrap();
/// ```
pub struct UpdateSchemaAction {
    additions: Vec<PendingAdd>,
    deletes: Vec<String>,
    renames: Vec<PendingRename>,
    doc_updates: Vec<PendingDocUpdate>,
    type_updates: Vec<PendingTypeUpdate>,
    nullability_changes: Vec<PendingNullabilityChange>,
    moves: Vec<PendingMove>,
    identifier_field_names: Option<Vec<String>>,
    union_schemas: Vec<Schema>,
    auto_assign_ids: bool,
    case_sensitive: bool,
    allow_incompatible_changes: bool,
}

impl UpdateSchemaAction {
    /// Creates a new empty `UpdateSchemaAction`.
    pub(crate) fn new() -> Self {
        Self {
            additions: Vec::new(),
            deletes: Vec::new(),
            renames: Vec::new(),
            doc_updates: Vec::new(),
            type_updates: Vec::new(),
            nullability_changes: Vec::new(),
            moves: Vec::new(),
            identifier_field_names: None,
            union_schemas: Vec::new(),
            auto_assign_ids: true,
            case_sensitive: true,
            allow_incompatible_changes: false,
        }
    }

    // --- Root-level additions ---

    /// Add a `NestedFieldRef` column to the table root.
    pub fn add_field(self, field: NestedFieldRef) -> Self {
        self.add_field_internal(None, field)
    }

    /// Add an optional column to the table root.
    ///
    /// The field ID is a placeholder (`0`) and will be auto-assigned at commit time.
    pub fn add_column(self, name: impl ToString, field_type: Type) -> Self {
        self.add_field(Arc::new(NestedField::optional(0, name, field_type)))
    }

    /// Add an optional column with a doc string to the table root.
    ///
    /// The field ID is a placeholder (`0`) and will be auto-assigned at commit time.
    pub fn add_column_with_doc(
        self,
        name: impl ToString,
        field_type: Type,
        doc: impl ToString,
    ) -> Self {
        self.add_field(Arc::new(
            NestedField::optional(0, name, field_type).with_doc(doc),
        ))
    }

    /// Add a required column to the table root.
    ///
    /// An `initial_default` value is required per the Iceberg spec: it is used to populate
    /// this field for all records that were written before the field was added.
    /// The field ID is a placeholder (`0`) and will be auto-assigned at commit time.
    pub fn add_required_column(
        self,
        name: impl ToString,
        field_type: Type,
        initial_default: Literal,
    ) -> Self {
        self.add_field(Arc::new(
            NestedField::required(0, name, field_type).with_initial_default(initial_default),
        ))
    }

    /// Add a required column with a doc string to the table root.
    ///
    /// An `initial_default` value is required per the Iceberg spec: it is used to populate
    /// this field for all records that were written before the field was added.
    /// The field ID is a placeholder (`0`) and will be auto-assigned at commit time.
    pub fn add_required_column_with_doc(
        self,
        name: impl ToString,
        field_type: Type,
        initial_default: Literal,
        doc: impl ToString,
    ) -> Self {
        self.add_field(Arc::new(
            NestedField::required(0, name, field_type)
                .with_initial_default(initial_default)
                .with_doc(doc),
        ))
    }

    // --- Nested additions ---

    /// Add a `NestedFieldRef` column under a parent struct identified by name.
    ///
    /// If the parent is a map, the column is added to the map value's struct.
    /// If the parent is a list, the column is added to the list element's struct.
    pub fn add_field_to(self, parent: impl ToString, field: NestedFieldRef) -> Self {
        self.add_field_internal(Some(parent.to_string()), field)
    }

    /// Add an optional column under a parent struct identified by name.
    ///
    /// The `parent` can be a dotted path (e.g. `"person"` or `"person.address"`).
    /// If the parent is a map, the column is added to the map value's struct.
    /// If the parent is a list, the column is added to the list element's struct.
    /// The field ID is a placeholder (`0`) and will be auto-assigned at commit time.
    pub fn add_column_to(
        self,
        parent: impl ToString,
        name: impl ToString,
        field_type: Type,
    ) -> Self {
        self.add_field_to(parent, Arc::new(NestedField::optional(0, name, field_type)))
    }

    /// Add an optional column with a doc string under a parent struct.
    ///
    /// See [`add_column_to`](Self::add_column_to) for parent path details.
    pub fn add_column_to_with_doc(
        self,
        parent: impl ToString,
        name: impl ToString,
        field_type: Type,
        doc: impl ToString,
    ) -> Self {
        self.add_field_to(
            parent,
            Arc::new(NestedField::optional(0, name, field_type).with_doc(doc)),
        )
    }

    /// Add a required column under a parent struct.
    ///
    /// See [`add_column_to`](Self::add_column_to) for parent path details.
    /// An `initial_default` value is required per the Iceberg spec.
    pub fn add_required_column_to(
        self,
        parent: impl ToString,
        name: impl ToString,
        field_type: Type,
        initial_default: Literal,
    ) -> Self {
        self.add_field_to(
            parent,
            Arc::new(
                NestedField::required(0, name, field_type).with_initial_default(initial_default),
            ),
        )
    }

    /// Add a required column with a doc string under a parent struct.
    ///
    /// See [`add_column_to`](Self::add_column_to) for parent path details.
    /// An `initial_default` value is required per the Iceberg spec.
    pub fn add_required_column_to_with_doc(
        self,
        parent: impl ToString,
        name: impl ToString,
        field_type: Type,
        initial_default: Literal,
        doc: impl ToString,
    ) -> Self {
        self.add_field_to(
            parent,
            Arc::new(
                NestedField::required(0, name, field_type)
                    .with_initial_default(initial_default)
                    .with_doc(doc),
            ),
        )
    }

    // --- Other builder methods ---

    /// Record a column deletion by name.
    ///
    /// At commit time, the column must exist in the current schema.
    /// Dotted paths are supported for nested fields (e.g. `"person.name"`),
    /// because `field_by_name` resolves dotted paths and the rebuild step
    /// filters by field ID at all struct levels.
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Delete the nested "name" field inside the "person" struct:
    /// tx.update_schema().delete_column("person.name");
    /// ```
    pub fn delete_column(mut self, name: impl ToString) -> Self {
        self.deletes.push(name.to_string());
        self
    }

    /// Disable automatic field ID assignment. When disabled, the placeholder IDs
    /// provided in builder methods are used as-is.
    pub fn disable_id_auto_assignment(mut self) -> Self {
        self.auto_assign_ids = false;
        self
    }

    // --- Rename and doc update ---

    /// Rename a column. The field ID is preserved; only the name changes.
    ///
    /// The `new_name` must not contain dots (`.`) and must be unique within
    /// the column's parent struct.
    pub fn rename_column(mut self, name: impl ToString, new_name: impl ToString) -> Self {
        self.renames.push(PendingRename {
            name: name.to_string(),
            new_name: new_name.to_string(),
        });
        self
    }

    /// Update (or clear) the documentation string for a column.
    ///
    /// Pass `Some("doc")` to set documentation, or `None` to clear it.
    pub fn update_column_doc(mut self, name: impl ToString, doc: Option<String>) -> Self {
        self.doc_updates.push(PendingDocUpdate {
            name: name.to_string(),
            new_doc: doc,
        });
        self
    }

    /// Set whether name resolution is case-sensitive (default: `true`).
    pub fn case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.case_sensitive = case_sensitive;
        self
    }

    // --- Type promotion and nullability ---

    /// Update a column's type. Only valid widenings (e.g. `int` → `long`,
    /// `float` → `double`, `decimal(p1,s)` → `decimal(p2,s)` where `p2 >= p1`)
    /// are allowed unless [`allow_incompatible_changes`](Self::allow_incompatible_changes)
    /// is set.
    pub fn update_column(mut self, name: impl ToString, new_type: Type) -> Self {
        self.type_updates.push(PendingTypeUpdate {
            name: name.to_string(),
            new_type,
        });
        self
    }

    /// Make a column optional (required → optional). No-op if already optional.
    ///
    /// Identifier fields cannot be made optional.
    pub fn make_column_optional(mut self, name: impl ToString) -> Self {
        self.nullability_changes.push(PendingNullabilityChange {
            name: name.to_string(),
            make_optional: true,
        });
        self
    }

    /// Make a column required (optional → required). This is an incompatible
    /// change and requires [`allow_incompatible_changes`](Self::allow_incompatible_changes).
    /// No-op if already required.
    pub fn require_column(mut self, name: impl ToString) -> Self {
        self.nullability_changes.push(PendingNullabilityChange {
            name: name.to_string(),
            make_optional: false,
        });
        self
    }

    /// Allow incompatible schema changes (e.g. narrowing types, requiring optional columns).
    pub fn allow_incompatible_changes(mut self) -> Self {
        self.allow_incompatible_changes = true;
        self
    }

    // --- Column moves ---

    /// Move a column to the first position within its parent struct.
    pub fn move_first(mut self, name: impl ToString) -> Self {
        self.moves.push(PendingMove {
            name: name.to_string(),
            position: MovePosition::First,
        });
        self
    }

    /// Move a column to appear before another column in the same parent struct.
    pub fn move_before(mut self, name: impl ToString, before_name: impl ToString) -> Self {
        self.moves.push(PendingMove {
            name: name.to_string(),
            position: MovePosition::Before(before_name.to_string()),
        });
        self
    }

    /// Move a column to appear after another column in the same parent struct.
    pub fn move_after(mut self, name: impl ToString, after_name: impl ToString) -> Self {
        self.moves.push(PendingMove {
            name: name.to_string(),
            position: MovePosition::After(after_name.to_string()),
        });
        self
    }

    // --- Identifier fields ---

    /// Set the identifier fields for the new schema by name.
    ///
    /// Names are resolved against the final schema state (after all additions,
    /// deletions, renames, type promotions, nullability changes, and moves have
    /// been applied). This replaces any existing identifier field configuration.
    ///
    /// Each named field must be a required, primitive type (not float or double),
    /// and all ancestor structs must also be required.
    pub fn set_identifier_fields(mut self, names: Vec<String>) -> Self {
        self.identifier_field_names = Some(names);
        self
    }

    // --- Union by name ---

    /// Merge another schema into this schema by matching column names.
    ///
    /// For each field in the provided schema:
    /// - If the field does not exist in the base schema, it is added.
    /// - If the field exists but is optional in the new schema and required in the
    ///   base schema, the base field is made optional.
    /// - If the field exists with a narrower type (e.g. `int` vs `long`), the type
    ///   is widened to the new schema's type.
    /// - If the field exists with a different doc, the doc is updated.
    /// - For struct fields, the merge recurses into nested fields.
    ///
    /// This follows the same algorithm as Java's `UnionByNameVisitor` and
    /// Python's `_UnionByNameVisitor`.
    pub fn union_by_name_with(mut self, schema: Schema) -> Self {
        self.union_schemas.push(schema);
        self
    }

    // --- Internal helpers ---

    fn add_field_internal(mut self, parent: Option<String>, field: NestedFieldRef) -> Self {
        self.additions.push(PendingAdd { parent, field });
        self
    }

    /// Resolve a field name against the schema, respecting case sensitivity.
    fn resolve_field<'a>(&self, schema: &'a Schema, name: &str) -> Result<&'a NestedFieldRef> {
        let field = if self.case_sensitive {
            schema.field_by_name(name)
        } else {
            schema.field_by_name_case_insensitive(name)
        };
        field.ok_or_else(|| {
            Error::new(
                ErrorKind::PreconditionFailed,
                format!("Cannot find column: {name}"),
            )
        })
    }
}

// ---------------------------------------------------------------------------
// ID assignment helpers
// ---------------------------------------------------------------------------

/// Recursively assign fresh field IDs to a `NestedField` and all its nested sub-fields.
///
/// This follows the same recursive pattern as `ReassignFieldIds::reassign_ids_visit_type`
/// from `crate::spec::schema::id_reassigner`, but operates on new fields with placeholder
/// IDs rather than reassigning an existing schema. `ReassignFieldIds` cannot be used
/// directly here because it rejects duplicate old IDs (all new fields share placeholder
/// ID `0`).
fn assign_fresh_ids(field: &NestedField, next_id: &mut i32) -> NestedFieldRef {
    *next_id += 1;
    let new_id = *next_id;
    let new_type = assign_fresh_ids_to_type(&field.field_type, next_id);

    Arc::new(NestedField {
        id: new_id,
        name: field.name.clone(),
        required: field.required,
        field_type: Box::new(new_type),
        doc: field.doc.clone(),
        initial_default: field.initial_default.clone(),
        write_default: field.write_default.clone(),
    })
}

/// Recursively assign fresh field IDs to all nested fields within a `Type`.
fn assign_fresh_ids_to_type(field_type: &Type, next_id: &mut i32) -> Type {
    match field_type {
        Type::Primitive(_) => field_type.clone(),
        Type::Struct(struct_type) => {
            let new_fields: Vec<NestedFieldRef> = struct_type
                .fields()
                .iter()
                .map(|f| assign_fresh_ids(f, next_id))
                .collect();
            Type::Struct(StructType::new(new_fields))
        }
        Type::List(list_type) => {
            let new_element = assign_fresh_ids(&list_type.element_field, next_id);
            Type::List(ListType {
                element_field: new_element,
            })
        }
        Type::Map(map_type) => {
            let new_key = assign_fresh_ids(&map_type.key_field, next_id);
            let new_value = assign_fresh_ids(&map_type.value_field, next_id);
            Type::Map(MapType {
                key_field: new_key,
                value_field: new_value,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Parent path resolution
// ---------------------------------------------------------------------------

/// Resolve a parent path to the target struct's parent field ID and a reference
/// to its `StructType`.
///
/// If the parent is a map, navigates to the value field. If a list, navigates to
/// the element field. The final target must be a struct type.
fn resolve_parent_target<'a>(
    base_schema: &'a Schema,
    parent: &str,
    case_sensitive: bool,
) -> Result<(i32, &'a StructType)> {
    let parent_field = if case_sensitive {
        base_schema.field_by_name(parent)
    } else {
        base_schema.field_by_name_case_insensitive(parent)
    };
    parent_field
        .ok_or_else(|| {
            Error::new(
                ErrorKind::PreconditionFailed,
                format!("Cannot add column: parent '{parent}' not found"),
            )
        })
        .and_then(|parent_field| match parent_field.field_type.as_ref() {
            Type::Struct(s) => Ok((parent_field.id, s)),
            Type::Map(m) => match m.value_field.field_type.as_ref() {
                Type::Struct(s) => Ok((m.value_field.id, s)),
                _ => Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot add column: map value of '{parent}' is not a struct"),
                )),
            },
            Type::List(l) => match l.element_field.field_type.as_ref() {
                Type::Struct(s) => Ok((l.element_field.id, s)),
                _ => Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot add column: list element of '{parent}' is not a struct"),
                )),
            },
            _ => Err(Error::new(
                ErrorKind::PreconditionFailed,
                format!("Cannot add column: parent '{parent}' is not a struct, map, or list"),
            )),
        })
}

// ---------------------------------------------------------------------------
// Schema tree rebuild
// ---------------------------------------------------------------------------

/// Accumulated field modifications applied during schema rebuild.
///
/// Consolidates all pending operations into a single context struct, making it
/// easy to extend with new operation types (renames, type updates, etc.) without
/// changing the `rebuild_fields`/`rebuild_field` signatures.
struct FieldModifications {
    adds: HashMap<i32, Vec<NestedFieldRef>>,
    delete_ids: HashSet<i32>,
    renames: HashMap<i32, String>,
    type_updates: HashMap<i32, Type>,
    doc_updates: HashMap<i32, Option<String>>,
    nullability: HashMap<i32, bool>,
}

impl FieldModifications {
    fn new(adds: HashMap<i32, Vec<NestedFieldRef>>, delete_ids: HashSet<i32>) -> Self {
        Self {
            adds,
            delete_ids,
            renames: HashMap::new(),
            type_updates: HashMap::new(),
            doc_updates: HashMap::new(),
            nullability: HashMap::new(),
        }
    }
}

/// Rebuild a slice of fields, applying deletions and additions at every level,
/// plus any root-level additions keyed by `TABLE_ROOT_ID`.
fn rebuild_fields(
    fields: &[NestedFieldRef],
    mods: &FieldModifications,
    parent_id: i32,
) -> Vec<NestedFieldRef> {
    fields
        .iter()
        .filter(|f| !mods.delete_ids.contains(&f.id))
        .map(|f| rebuild_field(f, mods))
        .chain(mods.adds.get(&parent_id).into_iter().flatten().cloned())
        .collect()
}

/// Recursively rebuild a single field, applying all pending modifications:
/// deletions, additions, renames, type updates, doc updates, and nullability changes.
fn rebuild_field(field: &NestedFieldRef, mods: &FieldModifications) -> NestedFieldRef {
    let new_type = match field.field_type.as_ref() {
        Type::Primitive(_) => {
            if let Some(t) = mods.type_updates.get(&field.id) {
                Box::new(t.clone())
            } else {
                field.field_type.clone()
            }
        }
        Type::Struct(s) => {
            let new_fields = rebuild_fields(s.fields(), mods, field.id);
            Box::new(Type::Struct(StructType::new(new_fields)))
        }
        Type::List(l) => {
            let new_element = rebuild_field(&l.element_field, mods);
            Box::new(Type::List(ListType {
                element_field: new_element,
            }))
        }
        Type::Map(m) => {
            let new_key = rebuild_field(&m.key_field, mods);
            let new_value = rebuild_field(&m.value_field, mods);
            Box::new(Type::Map(MapType {
                key_field: new_key,
                value_field: new_value,
            }))
        }
    };

    let name = mods
        .renames
        .get(&field.id)
        .cloned()
        .unwrap_or_else(|| field.name.clone());

    let doc = if let Some(new_doc) = mods.doc_updates.get(&field.id) {
        new_doc.clone()
    } else {
        field.doc.clone()
    };

    let required = mods
        .nullability
        .get(&field.id)
        .copied()
        .unwrap_or(field.required);

    Arc::new(NestedField {
        id: field.id,
        name,
        required,
        field_type: new_type,
        doc,
        initial_default: field.initial_default.clone(),
        write_default: field.write_default.clone(),
    })
}

// ---------------------------------------------------------------------------
// Move application
// ---------------------------------------------------------------------------

/// Apply a sequence of moves to a mutable list of fields.
///
/// Follows the same semantics as Java's `SchemaUpdate.ApplyChanges.moveFields()`:
/// for each move, remove the field from its current position and re-insert it
/// at the target position. The moves are applied sequentially, so later moves
/// see the results of earlier moves.
fn apply_moves(fields: &mut Vec<NestedFieldRef>, moves: &[ValidatedMove]) {
    for m in moves {
        let Some(pos) = fields.iter().position(|f| f.id == m.field_id) else {
            continue;
        };
        let field = fields.remove(pos);
        match &m.position {
            ValidatedPosition::First => fields.insert(0, field),
            ValidatedPosition::Before(ref_id) => {
                let ref_pos = fields
                    .iter()
                    .position(|f| f.id == *ref_id)
                    .expect("reference field for Before move not found after rebuild");
                fields.insert(ref_pos, field);
            }
            ValidatedPosition::After(ref_id) => {
                let ref_pos = fields
                    .iter()
                    .position(|f| f.id == *ref_id)
                    .expect("reference field for After move not found after rebuild");
                fields.insert(ref_pos + 1, field);
            }
        }
    }
}

/// Recursively apply moves at every struct level in the schema tree.
fn apply_moves_recursive(
    fields: &mut Vec<NestedFieldRef>,
    moves_by_parent: &HashMap<i32, Vec<ValidatedMove>>,
    parent_id: i32,
) {
    // Apply moves at this level.
    if let Some(moves) = moves_by_parent.get(&parent_id) {
        apply_moves(fields, moves);
    }

    // Recurse into nested structs, lists, and maps.
    // We need index-based iteration because we mutate fields[i] in place.
    #[allow(clippy::needless_range_loop)]
    for i in 0..fields.len() {
        let field = fields[i].clone();
        let needs_recurse = match field.field_type.as_ref() {
            Type::Struct(_) | Type::List(_) | Type::Map(_) => true,
            Type::Primitive(_) => false,
        };
        if !needs_recurse {
            continue;
        }
        match field.field_type.as_ref() {
            Type::Struct(s) => {
                let mut child_fields: Vec<NestedFieldRef> = s.fields().to_vec();
                apply_moves_recursive(&mut child_fields, moves_by_parent, field.id);
                fields[i] = Arc::new(NestedField {
                    id: field.id,
                    name: field.name.clone(),
                    required: field.required,
                    field_type: Box::new(Type::Struct(StructType::new(child_fields))),
                    doc: field.doc.clone(),
                    initial_default: field.initial_default.clone(),
                    write_default: field.write_default.clone(),
                });
            }
            Type::List(l) => {
                if let Type::Struct(s) = l.element_field.field_type.as_ref() {
                    let mut child_fields: Vec<NestedFieldRef> = s.fields().to_vec();
                    apply_moves_recursive(&mut child_fields, moves_by_parent, l.element_field.id);
                    let new_element = Arc::new(NestedField {
                        id: l.element_field.id,
                        name: l.element_field.name.clone(),
                        required: l.element_field.required,
                        field_type: Box::new(Type::Struct(StructType::new(child_fields))),
                        doc: l.element_field.doc.clone(),
                        initial_default: l.element_field.initial_default.clone(),
                        write_default: l.element_field.write_default.clone(),
                    });
                    fields[i] = Arc::new(NestedField {
                        id: field.id,
                        name: field.name.clone(),
                        required: field.required,
                        field_type: Box::new(Type::List(ListType {
                            element_field: new_element,
                        })),
                        doc: field.doc.clone(),
                        initial_default: field.initial_default.clone(),
                        write_default: field.write_default.clone(),
                    });
                }
            }
            Type::Map(m) => {
                if let Type::Struct(s) = m.value_field.field_type.as_ref() {
                    let mut child_fields: Vec<NestedFieldRef> = s.fields().to_vec();
                    apply_moves_recursive(&mut child_fields, moves_by_parent, m.value_field.id);
                    let new_value = Arc::new(NestedField {
                        id: m.value_field.id,
                        name: m.value_field.name.clone(),
                        required: m.value_field.required,
                        field_type: Box::new(Type::Struct(StructType::new(child_fields))),
                        doc: m.value_field.doc.clone(),
                        initial_default: m.value_field.initial_default.clone(),
                        write_default: m.value_field.write_default.clone(),
                    });
                    fields[i] = Arc::new(NestedField {
                        id: field.id,
                        name: field.name.clone(),
                        required: field.required,
                        field_type: Box::new(Type::Map(MapType {
                            key_field: m.key_field.clone(),
                            value_field: new_value,
                        })),
                        doc: field.doc.clone(),
                        initial_default: field.initial_default.clone(),
                        write_default: field.write_default.clone(),
                    });
                }
            }
            Type::Primitive(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Union by name decomposition
// ---------------------------------------------------------------------------

/// Accumulated operations decomposed from union schemas into the same
/// pending-operation types used by the rest of the commit pipeline.
struct UnionOps {
    additions: Vec<PendingAdd>,
    type_updates: Vec<PendingTypeUpdate>,
    nullability_changes: Vec<PendingNullabilityChange>,
    doc_updates: Vec<PendingDocUpdate>,
}

impl UnionOps {
    fn new() -> Self {
        Self {
            additions: Vec::new(),
            type_updates: Vec::new(),
            nullability_changes: Vec::new(),
            doc_updates: Vec::new(),
        }
    }
}

/// Decompose a union schema into pending add/update/nullability/doc operations
/// by walking the union schema against the base schema and comparing fields
/// by name at each struct level.
fn decompose_union_schema(
    base_schema: &Schema,
    union_schema: &Schema,
    case_sensitive: bool,
) -> Result<UnionOps> {
    let mut ops = UnionOps::new();
    decompose_union_fields(
        base_schema.as_struct().fields(),
        union_schema.as_struct().fields(),
        None,
        case_sensitive,
        &mut ops,
    )?;
    Ok(ops)
}

/// Recursively walk union fields against base fields, emitting pending operations
/// for new columns, type widenings, nullability relaxations, and doc updates.
fn decompose_union_fields(
    base_fields: &[NestedFieldRef],
    union_fields: &[NestedFieldRef],
    parent_path: Option<&str>,
    case_sensitive: bool,
    ops: &mut UnionOps,
) -> Result<()> {
    for union_field in union_fields {
        let base_field = find_field_by_name(base_fields, &union_field.name, case_sensitive);

        match base_field {
            None => {
                // Field is new in the union schema — add it.
                ops.additions.push(PendingAdd {
                    parent: parent_path.map(|s| s.to_string()),
                    field: Arc::new(NestedField {
                        id: 0, // placeholder, reassigned at commit time
                        name: union_field.name.clone(),
                        required: union_field.required,
                        field_type: union_field.field_type.clone(),
                        doc: union_field.doc.clone(),
                        initial_default: union_field.initial_default.clone(),
                        write_default: union_field.write_default.clone(),
                    }),
                });
            }
            Some(existing) => {
                let full_name = match parent_path {
                    Some(p) => format!("{p}.{}", existing.name),
                    None => existing.name.clone(),
                };

                // Nullability: if union field is optional and existing is required → relax.
                if !union_field.required && existing.required {
                    ops.nullability_changes.push(PendingNullabilityChange {
                        name: full_name.clone(),
                        make_optional: true,
                    });
                }

                // Compare types and recurse into nested structures.
                match (
                    existing.field_type.as_ref(),
                    union_field.field_type.as_ref(),
                ) {
                    (Type::Primitive(existing_prim), Type::Primitive(union_prim)) => {
                        if existing_prim != union_prim
                            && !is_type_promotion_allowed(union_prim, existing_prim)
                        {
                            // Union type cannot be promoted to existing type, meaning
                            // the union type is wider — queue a type update.
                            // (If the reverse promotion is also invalid, the commit
                            // validation will catch it.)
                            ops.type_updates.push(PendingTypeUpdate {
                                name: full_name.clone(),
                                new_type: union_field.field_type.as_ref().clone(),
                            });
                        }
                        // else: existing type is already wide enough → noop
                    }
                    (Type::Struct(existing_struct), Type::Struct(union_struct)) => {
                        decompose_union_fields(
                            existing_struct.fields(),
                            union_struct.fields(),
                            Some(&full_name),
                            case_sensitive,
                            ops,
                        )?;
                    }
                    (Type::List(existing_list), Type::List(union_list)) => {
                        // Recurse into struct elements if both list elements are structs.
                        if let (Type::Struct(es), Type::Struct(us)) = (
                            existing_list.element_field.field_type.as_ref(),
                            union_list.element_field.field_type.as_ref(),
                        ) {
                            decompose_union_fields(
                                es.fields(),
                                us.fields(),
                                Some(&full_name),
                                case_sensitive,
                                ops,
                            )?;
                        }
                    }
                    (Type::Map(existing_map), Type::Map(union_map)) => {
                        // Recurse into struct values if both map values are structs.
                        if let (Type::Struct(es), Type::Struct(us)) = (
                            existing_map.value_field.field_type.as_ref(),
                            union_map.value_field.field_type.as_ref(),
                        ) {
                            decompose_union_fields(
                                es.fields(),
                                us.fields(),
                                Some(&full_name),
                                case_sensitive,
                                ops,
                            )?;
                        }
                    }
                    _ => {
                        // Mismatched type categories (e.g. struct vs primitive) are
                        // silently skipped here; if the user also queued an explicit
                        // type update, commit validation will handle it.
                    }
                }

                // Doc update: if union field has a doc that differs from existing.
                if let Some(ref union_doc) = union_field.doc
                    && existing.doc.as_deref() != Some(union_doc)
                {
                    ops.doc_updates.push(PendingDocUpdate {
                        name: full_name,
                        new_doc: Some(union_doc.clone()),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Find a field by name within a slice of fields, respecting case sensitivity.
fn find_field_by_name<'a>(
    fields: &'a [NestedFieldRef],
    name: &str,
    case_sensitive: bool,
) -> Option<&'a NestedFieldRef> {
    if case_sensitive {
        fields.iter().find(|f| f.name == name)
    } else {
        let lower = name.to_lowercase();
        fields.iter().find(|f| f.name.to_lowercase() == lower)
    }
}

// ---------------------------------------------------------------------------
// TransactionAction implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl TransactionAction for UpdateSchemaAction {
    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        let base_schema = table.metadata().current_schema();
        let mut last_column_id = table.metadata().last_column_id();

        // --- 0. Decompose union schemas into pending operations ---
        let union_ops = {
            let mut combined = UnionOps::new();
            for union_schema in &self.union_schemas {
                let ops = decompose_union_schema(base_schema, union_schema, self.case_sensitive)?;
                combined.additions.extend(ops.additions);
                combined.type_updates.extend(ops.type_updates);
                combined.nullability_changes.extend(ops.nullability_changes);
                combined.doc_updates.extend(ops.doc_updates);
            }
            combined
        };

        // --- 1. Validate deletes ---
        // Build parent-to-child map for transitive identifier field protection.
        let id_by_field = crate::spec::schema::index::index_by_id(base_schema.as_struct())?;
        let identifier_ids: HashSet<i32> = base_schema.identifier_field_ids().collect();

        let delete_ids = self
            .deletes
            .iter()
            .map(|name: &String| {
                let field = self.resolve_field(base_schema, name)?;

                // Direct identifier field check.
                if identifier_ids.contains(&field.id) {
                    return Err(Error::new(
                        ErrorKind::PreconditionFailed,
                        format!("Cannot delete identifier field: {name}"),
                    ));
                }

                // Transitive check: deleting a struct that contains a nested
                // identifier field must also be rejected (matches Java behavior).
                fn contains_identifier_field(
                    field_type: &Type,
                    identifier_ids: &HashSet<i32>,
                ) -> Option<i32> {
                    match field_type {
                        Type::Struct(s) => {
                            for f in s.fields() {
                                if identifier_ids.contains(&f.id) {
                                    return Some(f.id);
                                }
                                if let Some(id) =
                                    contains_identifier_field(&f.field_type, identifier_ids)
                                {
                                    return Some(id);
                                }
                            }
                            None
                        }
                        Type::List(l) => {
                            contains_identifier_field(&l.element_field.field_type, identifier_ids)
                        }
                        Type::Map(m) => contains_identifier_field(
                            &m.value_field.field_type,
                            identifier_ids,
                        )
                        .or_else(|| {
                            contains_identifier_field(
                                &m.key_field.field_type,
                                identifier_ids,
                            )
                        }),
                        Type::Primitive(_) => None,
                    }
                }

                if let Some(nested_id) =
                    contains_identifier_field(&field.field_type, &identifier_ids)
                {
                    let nested_name = id_by_field
                        .get(&nested_id)
                        .map(|f| f.name.as_str())
                        .unwrap_or("unknown");
                    return Err(Error::new(
                        ErrorKind::PreconditionFailed,
                        format!(
                            "Cannot delete column '{name}': it contains nested identifier field '{nested_name}'"
                        ),
                    ));
                }

                Ok(field.id)
            })
            .collect::<Result<HashSet<i32>>>()?;

        // Pre-compute field IDs that will be renamed (their current name is freed).
        let renamed_field_ids: HashSet<i32> = self
            .renames
            .iter()
            .filter_map(|r| {
                if self.case_sensitive {
                    base_schema.field_by_name(&r.name)
                } else {
                    base_schema.field_by_name_case_insensitive(&r.name)
                }
                .map(|f| f.id)
            })
            .collect();

        // --- 2. Resolve parents, validate additions, assign IDs, and group by parent ID ---
        // We assign IDs inline (before grouping) to preserve the caller's insertion order,
        // since HashMap iteration order is non-deterministic.
        let mut additions_by_parent: HashMap<i32, Vec<NestedFieldRef>> = HashMap::new();
        // Track added field names → (field_id, parent_id) for move resolution.
        let mut added_name_to_id: HashMap<String, (i32, i32)> = HashMap::new();

        for pending in union_ops.additions.iter().chain(self.additions.iter()) {
            // Check that name does not contain ".".
            if pending.field.name.contains('.') {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!(
                        "Cannot add column with ambiguous name: {}. Use the `add_column_to` method to add a column to a nested struct.",
                        pending.field.name
                    ),
                ));
            }

            // Required columns without an initial default need allow_incompatible_changes.
            if pending.field.required
                && pending.field.initial_default.is_none()
                && !self.allow_incompatible_changes
            {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!(
                        "Incompatible change: cannot add required column without an initial default: {}",
                        pending.field.name
                    ),
                ));
            }

            let parent_id = match &pending.parent {
                None => {
                    // Root-level: check name conflict against root-level fields.
                    // A field being renamed away does not count as a conflict.
                    let existing = if self.case_sensitive {
                        base_schema.field_by_name(&pending.field.name)
                    } else {
                        base_schema.field_by_name_case_insensitive(&pending.field.name)
                    };
                    if let Some(existing) = existing
                        && !delete_ids.contains(&existing.id)
                        && !renamed_field_ids.contains(&existing.id)
                    {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot add column, name already exists: {}",
                                pending.field.name
                            ),
                        ));
                    }
                    TABLE_ROOT_ID
                }
                Some(parent_path) => {
                    // Nested: resolve parent, check name conflict within parent struct.
                    let (parent_id, parent_struct) =
                        resolve_parent_target(base_schema, parent_path, self.case_sensitive)?;

                    let name_matches = |f: &&NestedFieldRef| {
                        if self.case_sensitive {
                            f.name == pending.field.name
                        } else {
                            f.name.eq_ignore_ascii_case(&pending.field.name)
                        }
                    };
                    if parent_struct.fields().iter().any(|f| {
                        name_matches(&f)
                            && !delete_ids.contains(&f.id)
                            && !renamed_field_ids.contains(&f.id)
                    }) {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot add column, name already exists in '{parent_path}': {}",
                                pending.field.name
                            ),
                        ));
                    }

                    parent_id
                }
            };

            // Assign fresh IDs immediately, preserving insertion order.
            let field = if self.auto_assign_ids {
                assign_fresh_ids(&pending.field, &mut last_column_id)
            } else {
                pending.field.clone()
            };

            additions_by_parent
                .entry(parent_id)
                .or_default()
                .push(field.clone());

            // Record the added field's full name for move resolution.
            let full_name = match &pending.parent {
                None => field.name.clone(),
                Some(parent_path) => format!("{}.{}", parent_path, field.name),
            };
            added_name_to_id.insert(full_name, (field.id, parent_id));
        }

        // --- 3. Validate manual IDs when auto-assignment is disabled ---
        if !self.auto_assign_ids {
            let mut all_existing_ids: HashSet<i32> = HashSet::new();
            fn collect_ids(field: &NestedField, ids: &mut HashSet<i32>) {
                ids.insert(field.id);
                match field.field_type.as_ref() {
                    Type::Struct(s) => {
                        for f in s.fields() {
                            collect_ids(f, ids);
                        }
                    }
                    Type::List(l) => collect_ids(&l.element_field, ids),
                    Type::Map(m) => {
                        collect_ids(&m.key_field, ids);
                        collect_ids(&m.value_field, ids);
                    }
                    Type::Primitive(_) => {}
                }
            }
            for f in base_schema.as_struct().fields() {
                collect_ids(f, &mut all_existing_ids);
            }
            for fields in additions_by_parent.values() {
                for field in fields {
                    fn check_id_collision(
                        field: &NestedField,
                        existing: &HashSet<i32>,
                    ) -> std::result::Result<(), (i32, String)> {
                        if existing.contains(&field.id) {
                            return Err((field.id, field.name.clone()));
                        }
                        match field.field_type.as_ref() {
                            Type::Struct(s) => {
                                for f in s.fields() {
                                    check_id_collision(f, existing)?;
                                }
                            }
                            Type::List(l) => check_id_collision(&l.element_field, existing)?,
                            Type::Map(m) => {
                                check_id_collision(&m.key_field, existing)?;
                                check_id_collision(&m.value_field, existing)?;
                            }
                            Type::Primitive(_) => {}
                        }
                        Ok(())
                    }
                    if let Err((id, name)) = check_id_collision(field, &all_existing_ids) {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot add column '{name}': field ID {id} collides with an existing field"
                            ),
                        ));
                    }
                }
            }
        }

        // --- 4. Validate renames ---
        let mut rename_map: HashMap<i32, String> = HashMap::new();
        for pending in &self.renames {
            let field = self.resolve_field(base_schema, &pending.name)?;

            if delete_ids.contains(&field.id) {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot rename a deleted column: {}", pending.name),
                ));
            }

            if pending.new_name.contains('.') {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!(
                        "Cannot rename column to '{}': new name must not contain '.'",
                        pending.new_name
                    ),
                ));
            }

            // Verify the new name is unique among siblings in the same parent struct.
            let parent_map = crate::spec::schema::index::index_parents(base_schema.as_struct())?;
            let parent_id = parent_map.get(&field.id).copied().unwrap_or(TABLE_ROOT_ID);

            let siblings: &[NestedFieldRef] = if parent_id == TABLE_ROOT_ID {
                base_schema.as_struct().fields()
            } else {
                // Find the parent struct's fields.
                base_schema
                    .field_by_id(parent_id)
                    .and_then(|p| match p.field_type.as_ref() {
                        Type::Struct(s) => Some(s.fields()),
                        _ => None,
                    })
                    .unwrap_or(&[])
            };

            let name_conflict = siblings.iter().any(|sibling| {
                sibling.id != field.id
                    && !delete_ids.contains(&sibling.id)
                    && (sibling.name == pending.new_name
                        || rename_map
                            .get(&sibling.id)
                            .is_some_and(|n| n == &pending.new_name))
            });

            if name_conflict {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!(
                        "Cannot rename '{}' to '{}': name already exists in parent",
                        pending.name, pending.new_name
                    ),
                ));
            }

            rename_map.insert(field.id, pending.new_name.clone());
        }

        // --- 5. Validate doc updates ---
        let mut doc_update_map: HashMap<i32, Option<String>> = HashMap::new();
        for pending in union_ops.doc_updates.iter().chain(self.doc_updates.iter()) {
            let field = self.resolve_field(base_schema, &pending.name)?;

            if delete_ids.contains(&field.id) {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot update doc on a deleted column: {}", pending.name),
                ));
            }

            doc_update_map.insert(field.id, pending.new_doc.clone());
        }

        // --- 6. Validate type updates ---
        let mut type_update_map: HashMap<i32, Type> = HashMap::new();
        for pending in union_ops
            .type_updates
            .iter()
            .chain(self.type_updates.iter())
        {
            let field = self.resolve_field(base_schema, &pending.name)?;

            if delete_ids.contains(&field.id) {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot update type of a deleted column: {}", pending.name),
                ));
            }

            if !self.allow_incompatible_changes {
                match (field.field_type.as_ref(), &pending.new_type) {
                    (Type::Primitive(source), Type::Primitive(target)) => {
                        if !is_type_promotion_allowed(source, target) {
                            return Err(Error::new(
                                ErrorKind::PreconditionFailed,
                                format!(
                                    "Cannot change type of '{}' from {source} to {target}: not a valid type promotion",
                                    pending.name
                                ),
                            ));
                        }
                    }
                    _ => {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot change type of '{}': type updates only apply to primitive types",
                                pending.name
                            ),
                        ));
                    }
                }
            }

            type_update_map.insert(field.id, pending.new_type.clone());
        }

        // --- 6a. Validate nullability changes ---
        let mut nullability_map: HashMap<i32, bool> = HashMap::new();
        for pending in union_ops
            .nullability_changes
            .iter()
            .chain(self.nullability_changes.iter())
        {
            let field = self.resolve_field(base_schema, &pending.name)?;

            if delete_ids.contains(&field.id) {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!(
                        "Cannot change nullability of a deleted column: {}",
                        pending.name
                    ),
                ));
            }

            if pending.make_optional {
                // make_column_optional: required → optional
                if !field.required {
                    // Already optional — no-op.
                    continue;
                }
                // Cannot make an identifier field optional, unless
                // set_identifier_fields has been called and removed it from the set.
                let is_identifier = if let Some(ref names) = self.identifier_field_names {
                    // Check by name against the pending identifier set.
                    names.iter().any(|n| {
                        let resolved = if self.case_sensitive {
                            base_schema.field_by_name(n)
                        } else {
                            base_schema.field_by_name_case_insensitive(n)
                        };
                        resolved.is_some_and(|f| f.id == field.id)
                    })
                } else {
                    base_schema.identifier_field_ids().any(|id| id == field.id)
                };
                if is_identifier {
                    return Err(Error::new(
                        ErrorKind::PreconditionFailed,
                        format!("Cannot make identifier field optional: {}", pending.name),
                    ));
                }
                nullability_map.insert(field.id, false); // required = false
            } else {
                // require_column: optional → required
                if field.required {
                    // Already required — no-op.
                    continue;
                }
                if !self.allow_incompatible_changes {
                    return Err(Error::new(
                        ErrorKind::PreconditionFailed,
                        format!(
                            "Cannot make column required without allow_incompatible_changes: {}",
                            pending.name
                        ),
                    ));
                }
                nullability_map.insert(field.id, true); // required = true
            }
        }

        // --- 7. Validate moves ---
        // Build a name→(field_id, parent_id) resolver that accounts for:
        //   a) existing fields in the base schema
        //   b) pending renames (new_name → original field's ID & parent)
        //   c) newly added fields
        let parent_map = crate::spec::schema::index::index_parents(base_schema.as_struct())?;

        let resolve_for_move = |name: &str| -> Result<(i32, i32)> {
            // 1. Try base schema (existing fields, including deleted ones —
            //    the caller is responsible for checking delete_ids).
            let base_field = if self.case_sensitive {
                base_schema.field_by_name(name)
            } else {
                base_schema.field_by_name_case_insensitive(name)
            };
            if let Some(field) = base_field {
                let pid = parent_map.get(&field.id).copied().unwrap_or(TABLE_ROOT_ID);
                return Ok((field.id, pid));
            }

            // 2. Try pending renames (user may reference the new name).
            for (field_id, new_name) in &rename_map {
                let matches = if self.case_sensitive {
                    new_name == name
                } else {
                    new_name.to_lowercase() == name.to_lowercase()
                };
                if matches {
                    let pid = parent_map.get(field_id).copied().unwrap_or(TABLE_ROOT_ID);
                    return Ok((*field_id, pid));
                }
            }

            // 3. Try newly added fields.
            if let Some(&(field_id, parent_id)) = added_name_to_id.get(name) {
                return Ok((field_id, parent_id));
            }

            Err(Error::new(
                ErrorKind::PreconditionFailed,
                format!("Cannot move missing column: {name}"),
            ))
        };

        let mut moves_by_parent: HashMap<i32, Vec<ValidatedMove>> = HashMap::new();
        for pending in &self.moves {
            let (field_id, field_parent_id) = resolve_for_move(&pending.name)?;

            if delete_ids.contains(&field_id) {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    format!("Cannot move a deleted column: {}", pending.name),
                ));
            }

            let validated_pos = match &pending.position {
                MovePosition::First => ValidatedPosition::First,
                MovePosition::Before(ref_name) => {
                    let (ref_id, ref_parent_id) = resolve_for_move(ref_name)?;
                    if field_id == ref_id {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!("Cannot move '{}' before itself", pending.name),
                        ));
                    }
                    if field_parent_id != ref_parent_id {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot move '{}' before '{}': fields are in different structs",
                                pending.name, ref_name
                            ),
                        ));
                    }
                    ValidatedPosition::Before(ref_id)
                }
                MovePosition::After(ref_name) => {
                    let (ref_id, ref_parent_id) = resolve_for_move(ref_name)?;
                    if field_id == ref_id {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!("Cannot move '{}' after itself", pending.name),
                        ));
                    }
                    if field_parent_id != ref_parent_id {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot move '{}' after '{}': fields are in different structs",
                                pending.name, ref_name
                            ),
                        ));
                    }
                    ValidatedPosition::After(ref_id)
                }
            };

            moves_by_parent
                .entry(field_parent_id)
                .or_default()
                .push(ValidatedMove {
                    field_id,
                    position: validated_pos,
                });
        }

        // --- 8. Rebuild the schema tree with all modifications ---
        let mut mods = FieldModifications::new(additions_by_parent, delete_ids);
        mods.renames = rename_map;
        mods.doc_updates = doc_update_map;
        mods.type_updates = type_update_map;
        mods.nullability = nullability_map;
        let mut new_fields = rebuild_fields(base_schema.as_struct().fields(), &mods, TABLE_ROOT_ID);

        // --- 9. Apply moves (after additions are in place) ---
        if !moves_by_parent.is_empty() {
            apply_moves_recursive(&mut new_fields, &moves_by_parent, TABLE_ROOT_ID);
        }

        // --- 9a. Resolve identifier field names (if set_identifier_fields was called) ---
        //
        // Names are resolved against the rebuilt + moved fields, which reflect all
        // pending modifications (additions, deletions, renames, type promotions,
        // nullability changes, and moves). This matches the Java SchemaUpdate behavior
        // of resolving identifier names against the final schema state.
        let identifier_field_ids: Vec<i32> = if let Some(ref names) = self.identifier_field_names {
            // Build a temporary schema (without identifier fields) from the rebuilt
            // fields so we can use its name resolution (handles dotted paths, etc.).
            let temp_schema = Schema::builder().with_fields(new_fields.clone()).build()?;
            let temp_parents = crate::spec::schema::index::index_parents(temp_schema.as_struct())?;
            let temp_fields_by_id =
                crate::spec::schema::index::index_by_id(temp_schema.as_struct())?;

            let mut ids = Vec::with_capacity(names.len());
            for name in names {
                let field = if self.case_sensitive {
                    temp_schema.field_by_name(name)
                } else {
                    temp_schema.field_by_name_case_insensitive(name)
                };
                let field = field.ok_or_else(|| {
                    Error::new(
                        ErrorKind::PreconditionFailed,
                        format!("Cannot set identifier field: column '{name}' not found"),
                    )
                })?;

                // Must be required.
                if !field.required {
                    return Err(Error::new(
                        ErrorKind::PreconditionFailed,
                        format!("Cannot set identifier field '{name}': field is optional"),
                    ));
                }

                // Must be a primitive type (not float or double).
                match field.field_type.as_ref() {
                    Type::Primitive(p) => {
                        if matches!(p, PrimitiveType::Float | PrimitiveType::Double) {
                            return Err(Error::new(
                                ErrorKind::PreconditionFailed,
                                format!(
                                    "Cannot set identifier field '{name}': float and double types are not allowed"
                                ),
                            ));
                        }
                    }
                    _ => {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot set identifier field '{name}': must be a primitive type"
                            ),
                        ));
                    }
                }

                // All ancestor struct fields must be required (matches Java/Python).
                let mut current_id = field.id;
                while let Some(&parent_id) = temp_parents.get(&current_id) {
                    if let Some(parent_field) = temp_fields_by_id.get(&parent_id)
                        && !parent_field.required
                    {
                        return Err(Error::new(
                            ErrorKind::PreconditionFailed,
                            format!(
                                "Cannot set identifier field '{name}': ancestor field '{}' is optional",
                                parent_field.name
                            ),
                        ));
                    }
                    current_id = parent_id;
                }

                ids.push(field.id);
            }
            ids
        } else {
            base_schema.identifier_field_ids().collect()
        };

        // --- 10. Build the new schema ---
        let schema = Schema::builder()
            .with_fields(new_fields)
            .with_identifier_field_ids(identifier_field_ids)
            .build()?;

        let updates = vec![
            TableUpdate::AddSchema { schema },
            TableUpdate::SetCurrentSchema { schema_id: -1 },
        ];

        let requirements = vec![TableRequirement::CurrentSchemaIdMatch {
            current_schema_id: base_schema.schema_id(),
        }];

        Ok(ActionCommit::new(updates, requirements))
    }
}

#[cfg(test)]
mod tests {
    use std::io::BufReader;
    use std::sync::Arc;

    use as_any::Downcast;

    use crate::spec::{Literal, NestedField, PrimitiveType, StructType, TableMetadata, Type};
    use crate::table::Table;
    use crate::transaction::Transaction;
    use crate::transaction::action::{ApplyTransactionAction, TransactionAction};
    use crate::transaction::tests::make_v2_table;
    use crate::transaction::update_schema::UpdateSchemaAction;
    use crate::{ErrorKind, TableIdent, TableRequirement, TableUpdate};

    // The V2 test table has:
    //   last_column_id: 3
    //   current schema (id=1): x(1, req, long), y(2, req, long), z(3, req, long)
    //   identifier_field_ids: [1, 2]

    /// Build a V2 test table that includes nested types:
    ///
    ///   last_column_id: 14
    ///   current schema (id=0):
    ///     x(1, req, long)           -- identifier
    ///     y(2, req, long)           -- identifier
    ///     z(3, req, long)
    ///     person(4, opt, struct)
    ///       name(5, opt, string)
    ///       age(6, req, int)
    ///     tags(7, opt, list<struct>)
    ///       element(8, req, struct)
    ///         key(9, opt, string)
    ///         value(10, opt, string)
    ///     props(11, opt, map<string, struct>)
    ///       key(12, req, string)
    ///       value(13, req, struct)
    ///         data(14, opt, string)
    fn make_v2_table_with_nested() -> Table {
        let json = r#"{
            "format-version": 2,
            "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c2",
            "location": "s3://bucket/test/location",
            "last-sequence-number": 0,
            "last-updated-ms": 1602638573590,
            "last-column-id": 14,
            "current-schema-id": 0,
            "schemas": [
                {
                    "type": "struct",
                    "schema-id": 0,
                    "identifier-field-ids": [1, 2],
                    "fields": [
                        {"id": 1, "name": "x", "required": true, "type": "long"},
                        {"id": 2, "name": "y", "required": true, "type": "long"},
                        {"id": 3, "name": "z", "required": true, "type": "long"},
                        {"id": 4, "name": "person", "required": false, "type": {
                            "type": "struct",
                            "fields": [
                                {"id": 5, "name": "name", "required": false, "type": "string"},
                                {"id": 6, "name": "age", "required": true, "type": "int"}
                            ]
                        }},
                        {"id": 7, "name": "tags", "required": false, "type": {
                            "type": "list",
                            "element-id": 8,
                            "element": {
                                "type": "struct",
                                "fields": [
                                    {"id": 9, "name": "key", "required": false, "type": "string"},
                                    {"id": 10, "name": "value", "required": false, "type": "string"}
                                ]
                            },
                            "element-required": true
                        }},
                        {"id": 11, "name": "props", "required": false, "type": {
                            "type": "map",
                            "key-id": 12,
                            "key": "string",
                            "value-id": 13,
                            "value": {
                                "type": "struct",
                                "fields": [
                                    {"id": 14, "name": "data", "required": false, "type": "string"}
                                ]
                            },
                            "value-required": true
                        }}
                    ]
                }
            ],
            "default-spec-id": 0,
            "partition-specs": [
                {"spec-id": 0, "fields": []}
            ],
            "last-partition-id": 999,
            "default-sort-order-id": 0,
            "sort-orders": [
                {"order-id": 0, "fields": []}
            ],
            "properties": {},
            "current-snapshot-id": -1,
            "snapshots": []
        }"#;

        let reader = BufReader::new(json.as_bytes());
        let metadata = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        Table::builder()
            .metadata(metadata)
            .metadata_location("s3://bucket/test/location/metadata/v1.json".to_string())
            .identifier(TableIdent::from_strs(["ns1", "test1"]).unwrap())
            .file_io(crate::io::FileIOBuilder::new("memory").build().unwrap())
            .build()
            .unwrap()
    }

    /// Build a V2 test table with float and decimal columns for type promotion tests:
    ///
    ///   last_column_id: 5
    ///   current schema (id=0):
    ///     id(1, req, long)      -- identifier
    ///     score(2, opt, float)
    ///     amount(3, opt, decimal(10,2))
    ///     name(4, opt, string)
    ///     active(5, req, boolean)
    fn make_v2_table_for_type_tests() -> Table {
        let json = r#"{
            "format-version": 2,
            "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c3",
            "location": "s3://bucket/test/location",
            "last-sequence-number": 0,
            "last-updated-ms": 1602638573590,
            "last-column-id": 5,
            "current-schema-id": 0,
            "schemas": [
                {
                    "type": "struct",
                    "schema-id": 0,
                    "identifier-field-ids": [1],
                    "fields": [
                        {"id": 1, "name": "id", "required": true, "type": "long"},
                        {"id": 2, "name": "score", "required": false, "type": "float"},
                        {"id": 3, "name": "amount", "required": false, "type": "decimal(10, 2)"},
                        {"id": 4, "name": "name", "required": false, "type": "string"},
                        {"id": 5, "name": "active", "required": true, "type": "boolean"}
                    ]
                }
            ],
            "default-spec-id": 0,
            "partition-specs": [
                {"spec-id": 0, "fields": []}
            ],
            "last-partition-id": 999,
            "default-sort-order-id": 0,
            "sort-orders": [
                {"order-id": 0, "fields": []}
            ],
            "properties": {},
            "current-snapshot-id": -1,
            "snapshots": []
        }"#;

        let reader = BufReader::new(json.as_bytes());
        let metadata = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        Table::builder()
            .metadata(metadata)
            .metadata_location("s3://bucket/test/location/metadata/v1.json".to_string())
            .identifier(TableIdent::from_strs(["ns1", "test1"]).unwrap())
            .file_io(crate::io::FileIOBuilder::new("memory").build().unwrap())
            .build()
            .unwrap()
    }

    // -----------------------------------------------------------------------
    // Existing root-level tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_add_column() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .add_column("new_col", Type::Primitive(PrimitiveType::Int));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();
        let requirements = action_commit.take_requirements();

        assert_eq!(updates.len(), 2);

        // Extract the new schema from the AddSchema update.
        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // The new field should have ID = last_column_id + 1 = 4.
        let new_field = new_schema
            .field_by_name("new_col")
            .expect("new_col should exist");
        assert_eq!(new_field.id, 4);
        assert!(!new_field.required);
        assert_eq!(*new_field.field_type, Type::Primitive(PrimitiveType::Int));
        assert!(new_field.doc.is_none());

        // Original fields should still be there.
        assert!(new_schema.field_by_name("x").is_some());
        assert!(new_schema.field_by_name("y").is_some());
        assert!(new_schema.field_by_name("z").is_some());

        assert_eq!(updates[1], TableUpdate::SetCurrentSchema { schema_id: -1 });

        // Verify requirement.
        assert_eq!(requirements.len(), 1);
        assert_eq!(requirements[0], TableRequirement::CurrentSchemaIdMatch {
            current_schema_id: table.metadata().current_schema().schema_id()
        });
    }

    #[tokio::test]
    async fn test_add_column_with_doc() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_column_with_doc(
            "documented_col",
            Type::Primitive(PrimitiveType::String),
            "A documented column",
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let field = new_schema
            .field_by_name("documented_col")
            .expect("documented_col should exist");
        assert_eq!(field.id, 4);
        assert!(!field.required);
        assert_eq!(field.doc.as_deref(), Some("A documented column"));
    }

    #[tokio::test]
    async fn test_add_required_column_with_initial_default() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_required_column(
            "req_col",
            Type::Primitive(PrimitiveType::Int),
            Literal::int(0),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let field = new_schema
            .field_by_name("req_col")
            .expect("req_col should exist");
        assert_eq!(field.id, 4);
        assert!(field.required);
        assert_eq!(field.initial_default, Some(Literal::int(0)));
    }

    #[tokio::test]
    async fn test_add_column_name_conflict_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // "x" already exists in the V2 test schema.
        let action = tx
            .update_schema()
            .add_column("x", Type::Primitive(PrimitiveType::Int));

        let result = Arc::new(action).commit(&table).await;
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("should reject adding a column with an existing name"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("already exists"),
            "error should mention name conflict, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_delete_column() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // z is not an identifier field, so we can delete it.
        let action = tx.update_schema().delete_column("z");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert!(
            new_schema.field_by_name("z").is_none(),
            "z should be deleted"
        );
        assert!(new_schema.field_by_name("x").is_some());
        assert!(new_schema.field_by_name("y").is_some());
    }

    #[tokio::test]
    async fn test_delete_missing_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().delete_column("nonexistent");

        let result = Arc::new(action).commit(&table).await;
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("should reject deleting a non-existent column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("nonexistent"),
            "error should mention the missing column, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_add_and_delete_combined() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Delete z, add a new column.
        let action = tx
            .update_schema()
            .delete_column("z")
            .add_column("w", Type::Primitive(PrimitiveType::Boolean));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert!(
            new_schema.field_by_name("z").is_none(),
            "z should be deleted"
        );
        let w = new_schema.field_by_name("w").expect("w should exist");
        assert_eq!(w.id, 4);
        assert!(!w.required);
    }

    #[tokio::test]
    async fn test_delete_and_readd_same_name() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Delete z, then add a new column named z -- should succeed.
        let action = tx
            .update_schema()
            .delete_column("z")
            .add_column("z", Type::Primitive(PrimitiveType::Boolean));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let z = new_schema
            .field_by_name("z")
            .expect("z should exist with new type");
        assert_eq!(z.id, 4); // new ID, not the old 3
        assert_eq!(*z.field_type, Type::Primitive(PrimitiveType::Boolean));
    }

    #[test]
    fn test_apply() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let tx = tx
            .update_schema()
            .add_column("new_col", Type::Primitive(PrimitiveType::Int))
            .apply(tx)
            .unwrap();

        assert_eq!(tx.actions.len(), 1);
        (*tx.actions[0])
            .downcast_ref::<UpdateSchemaAction>()
            .expect("UpdateSchemaAction was not applied to Transaction!");
    }

    // -----------------------------------------------------------------------
    // Nested add tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_add_column_to_struct() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // Add "email" to the "person" struct.
        let action = tx.update_schema().add_column_to(
            "person",
            "email",
            Type::Primitive(PrimitiveType::String),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // "email" should be nested under "person" with ID = last_column_id + 1 = 15.
        let email = new_schema
            .field_by_name("person.email")
            .expect("person.email should exist");
        assert_eq!(email.id, 15);
        assert!(!email.required);
        assert_eq!(*email.field_type, Type::Primitive(PrimitiveType::String));

        // Original nested fields should still be there.
        assert!(new_schema.field_by_name("person.name").is_some());
        assert!(new_schema.field_by_name("person.age").is_some());
    }

    #[tokio::test]
    async fn test_add_column_to_struct_with_doc() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_column_to_with_doc(
            "person",
            "phone",
            Type::Primitive(PrimitiveType::String),
            "Phone number",
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let phone = new_schema
            .field_by_name("person.phone")
            .expect("person.phone should exist");
        assert_eq!(phone.id, 15);
        assert_eq!(phone.doc.as_deref(), Some("Phone number"));
    }

    #[tokio::test]
    async fn test_add_column_to_list_element_struct() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "tags" is a list<struct{key, value}>. Adding to the list navigates to its
        // element struct automatically.
        let action = tx.update_schema().add_column_to(
            "tags",
            "score",
            Type::Primitive(PrimitiveType::Double),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // The list element struct should now contain "score".
        let score = new_schema
            .field_by_name("tags.element.score")
            .expect("tags.element.score should exist");
        assert_eq!(score.id, 15);
        assert!(!score.required);

        // Existing fields preserved.
        assert!(new_schema.field_by_name("tags.element.key").is_some());
        assert!(new_schema.field_by_name("tags.element.value").is_some());
    }

    #[tokio::test]
    async fn test_add_column_to_map_value_struct() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "props" is a map<string, struct{data}>. Adding to the map navigates to its
        // value struct automatically.
        let action = tx.update_schema().add_column_to(
            "props",
            "version",
            Type::Primitive(PrimitiveType::Int),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let version = new_schema
            .field_by_name("props.value.version")
            .expect("props.value.version should exist");
        assert_eq!(version.id, 15);

        // Existing map value fields preserved.
        assert!(new_schema.field_by_name("props.value.data").is_some());
    }

    #[tokio::test]
    async fn test_add_column_to_nonexistent_parent_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_column_to(
            "nonexistent",
            "col",
            Type::Primitive(PrimitiveType::Int),
        );

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject adding to a nonexistent parent"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("nonexistent"),
            "error should mention the missing parent, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_add_column_to_primitive_parent_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "x" is a primitive (long), not a struct.
        let action =
            tx.update_schema()
                .add_column_to("x", "col", Type::Primitive(PrimitiveType::Int));

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject adding to a primitive parent"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("not a struct"),
            "error should mention type mismatch, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_add_column_to_nested_name_conflict_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "name" already exists in the "person" struct.
        let action = tx.update_schema().add_column_to(
            "person",
            "name",
            Type::Primitive(PrimitiveType::String),
        );

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject adding a column with conflicting name"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("already exists"),
            "error should mention name conflict, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_root_and_nested_add_combined() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // Add a root column and a nested column in the same action.
        let action = tx
            .update_schema()
            .add_column("root_col", Type::Primitive(PrimitiveType::Boolean))
            .add_column_to("person", "email", Type::Primitive(PrimitiveType::String));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // Root column gets the first fresh ID.
        let root_col = new_schema
            .field_by_name("root_col")
            .expect("root_col should exist");
        assert_eq!(root_col.id, 15);

        // Nested column gets the next ID.
        let email = new_schema
            .field_by_name("person.email")
            .expect("person.email should exist");
        assert_eq!(email.id, 16);
    }

    #[tokio::test]
    async fn test_add_nested_struct_type_with_fresh_ids() {
        // Exercises the assign_fresh_ids bug fix: adding a new column whose TYPE
        // contains nested fields (e.g. a struct column). All sub-fields must receive
        // fresh IDs, not placeholder 0.
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_column(
            "address",
            Type::Struct(StructType::new(vec![
                NestedField::optional(0, "street", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::optional(0, "city", Type::Primitive(PrimitiveType::String)).into(),
            ])),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // "address" gets ID 4 (last_column_id=3, +1).
        let address = new_schema
            .field_by_name("address")
            .expect("address should exist");
        assert_eq!(address.id, 4);

        // Sub-fields get IDs 5 and 6.
        let street = new_schema
            .field_by_name("address.street")
            .expect("address.street should exist");
        assert_eq!(street.id, 5);

        let city = new_schema
            .field_by_name("address.city")
            .expect("address.city should exist");
        assert_eq!(city.id, 6);
    }

    // -----------------------------------------------------------------------
    // Rename tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_rename_column() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().rename_column("z", "zz");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // z should be renamed to zz, preserving field ID 3.
        assert!(new_schema.field_by_name("z").is_none());
        let zz = new_schema.field_by_id(3).expect("field 3 should exist");
        assert_eq!(zz.name, "zz");
    }

    #[tokio::test]
    async fn test_rename_nested_column() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().rename_column("person.name", "full_name");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // person.name (id=5) should be renamed to full_name, keeping the same ID.
        assert!(new_schema.field_by_name("person.name").is_none());
        let renamed = new_schema.field_by_id(5).expect("field 5 should exist");
        assert_eq!(renamed.name, "full_name");
    }

    #[tokio::test]
    async fn test_rename_to_existing_name_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // "y" already exists as a sibling of "z".
        let action = tx.update_schema().rename_column("z", "y");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject renaming to an existing name"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("already exists"));
    }

    #[tokio::test]
    async fn test_rename_deleted_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .delete_column("z")
            .rename_column("z", "zz");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject renaming a deleted column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("deleted"));
    }

    #[tokio::test]
    async fn test_rename_nonexistent_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().rename_column("nonexistent", "new_name");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject renaming a nonexistent column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("Cannot find column"));
    }

    #[tokio::test]
    async fn test_rename_with_dot_in_new_name_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().rename_column("z", "a.b");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject rename with dot in new name"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("must not contain '.'"));
    }

    #[tokio::test]
    async fn test_rename_and_add_old_name() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Rename "z" to "zz", then add a new "z".
        let action = tx
            .update_schema()
            .rename_column("z", "zz")
            .add_column("z", Type::Primitive(PrimitiveType::Boolean));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let zz = new_schema.field_by_id(3).expect("field 3 should exist");
        assert_eq!(zz.name, "zz");

        let new_z = new_schema.field_by_id(4).expect("field 4 should exist");
        assert_eq!(new_z.name, "z");
        assert_eq!(*new_z.field_type, Type::Primitive(PrimitiveType::Boolean));
    }

    // -----------------------------------------------------------------------
    // Doc update tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_update_column_doc() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .update_column_doc("z", Some("The Z column".to_string()));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let z = new_schema.field_by_name("z").expect("z should exist");
        assert_eq!(z.doc.as_deref(), Some("The Z column"));
    }

    #[tokio::test]
    async fn test_update_column_doc_nested() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .update_column_doc("person.name", Some("Full legal name".to_string()));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let name = new_schema
            .field_by_name("person.name")
            .expect("person.name should exist");
        assert_eq!(name.doc.as_deref(), Some("Full legal name"));
    }

    #[tokio::test]
    async fn test_update_doc_on_deleted_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .delete_column("z")
            .update_column_doc("z", Some("doc".to_string()));

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject doc update on a deleted column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("deleted"));
    }

    // -----------------------------------------------------------------------
    // Case sensitivity tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_case_insensitive_resolve() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // "Z" (uppercase) should resolve to field "z" when case-insensitive.
        let action = tx
            .update_schema()
            .case_sensitive(false)
            .update_column_doc("Z", Some("case-insensitive doc".to_string()));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let z = new_schema.field_by_name("z").expect("z should exist");
        assert_eq!(z.doc.as_deref(), Some("case-insensitive doc"));
    }

    #[tokio::test]
    async fn test_case_insensitive_rename() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .case_sensitive(false)
            .rename_column("Z", "zz");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert!(new_schema.field_by_name("z").is_none());
        let zz = new_schema.field_by_id(3).expect("field 3 should exist");
        assert_eq!(zz.name, "zz");
    }

    // -----------------------------------------------------------------------
    // Type promotion tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_update_column_int_to_long() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person.age is int (field 6)
        let action = tx
            .update_schema()
            .update_column("person.age", Type::Primitive(PrimitiveType::Long));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let age = new_schema.field_by_id(6).expect("field 6 should exist");
        assert_eq!(*age.field_type, Type::Primitive(PrimitiveType::Long));
    }

    #[tokio::test]
    async fn test_update_column_float_to_double() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .update_column("score", Type::Primitive(PrimitiveType::Double));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let score = new_schema
            .field_by_name("score")
            .expect("score should exist");
        assert_eq!(*score.field_type, Type::Primitive(PrimitiveType::Double));
    }

    #[tokio::test]
    async fn test_update_column_decimal_widen_precision() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().update_column(
            "amount",
            Type::Primitive(PrimitiveType::Decimal {
                precision: 20,
                scale: 2,
            }),
        );

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let amount = new_schema
            .field_by_name("amount")
            .expect("amount should exist");
        assert_eq!(
            *amount.field_type,
            Type::Primitive(PrimitiveType::Decimal {
                precision: 20,
                scale: 2
            })
        );
    }

    #[tokio::test]
    async fn test_update_column_decimal_change_scale_fails() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().update_column(
            "amount",
            Type::Primitive(PrimitiveType::Decimal {
                precision: 10,
                scale: 4,
            }),
        );

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject scale change"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("not a valid type promotion"));
    }

    #[tokio::test]
    async fn test_update_column_invalid_promotion_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // x is Long, cannot narrow to Int.
        let action = tx
            .update_schema()
            .update_column("x", Type::Primitive(PrimitiveType::Int));

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject invalid promotion"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("not a valid type promotion"));
    }

    #[tokio::test]
    async fn test_update_column_incompatible_with_flag() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // x is Long, narrowing to Int should work with allow_incompatible_changes.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .update_column("x", Type::Primitive(PrimitiveType::Int));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let x = new_schema.field_by_name("x").expect("x should exist");
        assert_eq!(*x.field_type, Type::Primitive(PrimitiveType::Int));
    }

    #[tokio::test]
    async fn test_update_nested_column_type() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person.age is Int, promote to Long.
        let action = tx
            .update_schema()
            .update_column("person.age", Type::Primitive(PrimitiveType::Long));

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let age = new_schema.field_by_id(6).expect("person.age should exist");
        assert_eq!(*age.field_type, Type::Primitive(PrimitiveType::Long));
    }

    // -----------------------------------------------------------------------
    // Nullability tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_make_column_optional() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // z is required and not an identifier field.
        let action = tx.update_schema().make_column_optional("z");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let z = new_schema.field_by_name("z").expect("z should exist");
        assert!(!z.required);
    }

    #[tokio::test]
    async fn test_make_column_optional_already_optional() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person.name (field 5) is already optional. Should be no-op.
        let action = tx.update_schema().make_column_optional("person.name");

        // Should succeed without errors (no-op).
        Arc::new(action).commit(&table).await.unwrap();
    }

    #[tokio::test]
    async fn test_make_identifier_column_optional_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // x is an identifier field (id=1).
        let action = tx.update_schema().make_column_optional("x");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject making identifier column optional"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("identifier field"));
    }

    #[tokio::test]
    async fn test_require_column() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person.name (field 5) is optional.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .require_column("person.name");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let name = new_schema.field_by_id(5).expect("field 5 should exist");
        assert!(name.required);
    }

    #[tokio::test]
    async fn test_require_column_without_flag_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person.name is optional, requiring without the flag should fail.
        let action = tx.update_schema().require_column("person.name");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject requiring column without flag"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("allow_incompatible_changes"));
    }

    // -----------------------------------------------------------------------
    // Move tests
    // -----------------------------------------------------------------------

    /// Helper to extract field names in order from a schema.
    fn root_field_names(schema: &crate::spec::Schema) -> Vec<String> {
        schema
            .as_struct()
            .fields()
            .iter()
            .map(|f| f.name.clone())
            .collect()
    }

    #[tokio::test]
    async fn test_move_first() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Move "z" to first position. Original order: x, y, z
        let action = tx.update_schema().move_first("z");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert_eq!(root_field_names(new_schema), vec!["z", "x", "y"]);
    }

    #[tokio::test]
    async fn test_move_before() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Move "z" before "x". Original: x, y, z → z, x, y
        let action = tx.update_schema().move_before("z", "x");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert_eq!(root_field_names(new_schema), vec!["z", "x", "y"]);
    }

    #[tokio::test]
    async fn test_move_after() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Move "x" after "z". Original: x, y, z → y, z, x
        let action = tx.update_schema().move_after("x", "z");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert_eq!(root_field_names(new_schema), vec!["y", "z", "x"]);
    }

    #[tokio::test]
    async fn test_move_nested_field() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // person has fields: name(5), age(6). Move age before name.
        let action = tx.update_schema().move_before("person.age", "person.name");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let person = new_schema
            .field_by_name("person")
            .expect("person should exist");
        let person_struct = match person.field_type.as_ref() {
            Type::Struct(s) => s,
            _ => panic!("person should be a struct"),
        };
        let field_names: Vec<&str> = person_struct
            .fields()
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(field_names, vec!["age", "name"]);
    }

    #[tokio::test]
    async fn test_move_different_parent_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "x" is root-level, "person.name" is nested. Different parents.
        let action = tx.update_schema().move_before("x", "person.name");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject move across different structs"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("different structs"));
    }

    #[tokio::test]
    async fn test_move_nonexistent_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().move_first("nonexistent");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject moving a nonexistent column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("missing column"));
    }

    #[tokio::test]
    async fn test_move_deleted_column_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().delete_column("z").move_first("z");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject moving a deleted column"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("deleted"));
    }

    #[tokio::test]
    async fn test_multiple_moves_sequential() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Original: x, y, z
        // Move z first → z, x, y
        // Move y first → y, z, x
        let action = tx.update_schema().move_first("z").move_first("y");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert_eq!(root_field_names(new_schema), vec!["y", "z", "x"]);
    }

    #[tokio::test]
    async fn test_move_self_before_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().move_before("z", "z");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject moving before itself"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.message().contains("before itself"));
    }

    #[tokio::test]
    async fn test_move_newly_added_column() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Add a new column and immediately move it to first position.
        let action = tx
            .update_schema()
            .add_column("w", Type::Primitive(PrimitiveType::Boolean))
            .move_first("w");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert_eq!(root_field_names(new_schema), vec!["w", "x", "y", "z"]);
    }

    // -----------------------------------------------------------------------
    // Set identifier field tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn test_set_identifier_fields() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Original identifiers are [1, 2] (x, y). Change to [x, z].
        let action = tx
            .update_schema()
            .set_identifier_fields(vec!["x".to_string(), "z".to_string()]);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let ids: Vec<i32> = new_schema.identifier_field_ids().collect();
        assert!(ids.contains(&1), "x (id=1) should be identifier");
        assert!(ids.contains(&3), "z (id=3) should be identifier");
        assert!(!ids.contains(&2), "y (id=2) should NOT be identifier");
        assert_eq!(ids.len(), 2);
    }

    #[tokio::test]
    async fn test_set_identifier_fields_optional_fails() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        // "name" (id=4) is optional — cannot be an identifier field.
        let action = tx
            .update_schema()
            .set_identifier_fields(vec!["id".to_string(), "name".to_string()]);

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject optional field as identifier"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("optional"),
            "error should mention optional, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_set_identifier_fields_float_fails() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        // "score" (id=2) is a float — make it required first, then try to set as identifier.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .require_column("score")
            .set_identifier_fields(vec!["id".to_string(), "score".to_string()]);

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject float field as identifier"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("float and double"),
            "error should mention float/double, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_set_identifier_fields_after_rename() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Rename "z" to "zz", then set identifiers using the new name.
        let action = tx
            .update_schema()
            .rename_column("z", "zz")
            .set_identifier_fields(vec!["x".to_string(), "zz".to_string()]);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let ids: Vec<i32> = new_schema.identifier_field_ids().collect();
        assert!(ids.contains(&1), "x (id=1) should be identifier");
        assert!(
            ids.contains(&3),
            "zz (id=3, renamed from z) should be identifier"
        );
        assert_eq!(ids.len(), 2);

        // Verify the field was indeed renamed.
        assert!(new_schema.field_by_name("zz").is_some());
        assert!(new_schema.field_by_name("z").is_none());
    }

    #[tokio::test]
    async fn test_set_identifier_fields_nonexistent_fails() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx
            .update_schema()
            .set_identifier_fields(vec!["x".to_string(), "nonexistent".to_string()]);

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject nonexistent column as identifier"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("not found"),
            "error should mention not found, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_set_identifier_fields_struct_type_fails() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "person" is an optional struct — fails on "optional" first.
        // Make it required, then the "must be primitive" check triggers.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .require_column("person")
            .set_identifier_fields(vec!["x".to_string(), "person".to_string()]);

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject struct field as identifier"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.message().contains("primitive type"),
            "error should mention primitive type, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn test_set_identifier_fields_with_require_column() {
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        // "name" (id=4) is optional. Make it required, then set as identifier.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .require_column("name")
            .set_identifier_fields(vec!["id".to_string(), "name".to_string()]);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let ids: Vec<i32> = new_schema.identifier_field_ids().collect();
        assert!(ids.contains(&1), "id (id=1) should be identifier");
        assert!(ids.contains(&4), "name (id=4) should be identifier");
        assert_eq!(ids.len(), 2);

        // Verify name is now required.
        let name_field = new_schema.field_by_name("name").unwrap();
        assert!(name_field.required);
    }

    // -----------------------------------------------------------------------
    // Union by name tests
    // -----------------------------------------------------------------------

    /// Helper: build a Schema directly for union_by_name_with tests.
    fn build_schema(fields: Vec<crate::spec::NestedFieldRef>) -> crate::spec::Schema {
        crate::spec::Schema::builder()
            .with_fields(fields)
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn test_union_by_name_adds_missing_columns() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Union schema has an extra column "w".
        let union_schema = build_schema(vec![
            Arc::new(NestedField::required(
                1,
                "x",
                Type::Primitive(PrimitiveType::Long),
            )),
            Arc::new(NestedField::optional(
                10,
                "w",
                Type::Primitive(PrimitiveType::String),
            )),
        ]);

        let action = tx.update_schema().union_by_name_with(union_schema);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // "w" should have been added with a fresh ID.
        let w = new_schema.field_by_name("w").expect("w should exist");
        assert_eq!(w.id, 4); // next after last_column_id=3
        assert!(!w.required);
        assert_eq!(*w.field_type, Type::Primitive(PrimitiveType::String));

        // Original fields still present.
        assert!(new_schema.field_by_name("x").is_some());
        assert!(new_schema.field_by_name("y").is_some());
        assert!(new_schema.field_by_name("z").is_some());
    }

    #[tokio::test]
    async fn test_union_by_name_widens_types() {
        // Use the type_tests table which has a float column we can widen.
        let table = make_v2_table_for_type_tests();
        let tx = Transaction::new(&table);

        // Widen "score" from float to double.
        let union_schema = build_schema(vec![
            Arc::new(NestedField::required(
                1,
                "id",
                Type::Primitive(PrimitiveType::Long),
            )),
            Arc::new(NestedField::optional(
                2,
                "score",
                Type::Primitive(PrimitiveType::Double),
            )),
        ]);

        let action = tx.update_schema().union_by_name_with(union_schema);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let score = new_schema.field_by_name("score").unwrap();
        assert_eq!(
            *score.field_type,
            Type::Primitive(PrimitiveType::Double),
            "score should be widened to double"
        );
    }

    #[tokio::test]
    async fn test_union_by_name_nested_struct() {
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // Union schema adds "email" to the "person" struct.
        let union_schema = build_schema(vec![Arc::new(NestedField::optional(
            100,
            "person",
            Type::Struct(StructType::new(vec![
                Arc::new(NestedField::optional(
                    101,
                    "name",
                    Type::Primitive(PrimitiveType::String),
                )),
                Arc::new(NestedField::optional(
                    102,
                    "email",
                    Type::Primitive(PrimitiveType::String),
                )),
            ])),
        ))]);

        let action = tx.update_schema().union_by_name_with(union_schema);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        // "person.email" should have been added.
        let email = new_schema
            .field_by_name("person.email")
            .expect("person.email should exist");
        assert!(!email.required);
        assert_eq!(*email.field_type, Type::Primitive(PrimitiveType::String));

        // Original fields still present.
        assert!(new_schema.field_by_name("person.name").is_some());
        assert!(new_schema.field_by_name("person.age").is_some());
    }

    #[tokio::test]
    async fn test_union_by_name_makes_optional() {
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Union schema has "z" as optional (existing is required).
        let union_schema = build_schema(vec![Arc::new(NestedField::optional(
            3,
            "z",
            Type::Primitive(PrimitiveType::Long),
        ))]);

        let action = tx.update_schema().union_by_name_with(union_schema);

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let z = new_schema.field_by_name("z").unwrap();
        assert!(!z.required, "z should now be optional");
        assert_eq!(z.id, 3, "field ID should be preserved");
    }

    // =======================================================================
    // Correctness fix tests (Java/Python parity)
    // =======================================================================

    #[tokio::test]
    async fn test_add_required_column_allowed_with_incompatible_flag() {
        // Bug fix: add_column with required + no default should succeed
        // when allow_incompatible_changes is set (matches Java behavior).
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Use add_field directly to create a required field without initial_default.
        let action = tx
            .update_schema()
            .allow_incompatible_changes()
            .add_field(Arc::new(NestedField::required(
                0,
                "strict_col",
                Type::Primitive(PrimitiveType::String),
            )));

        let mut action_commit = match Arc::new(action).commit(&table).await {
            Ok(ac) => ac,
            Err(e) => panic!(
                "required column without default should be allowed with allow_incompatible_changes: {e}"
            ),
        };
        let updates = action_commit.take_updates();
        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };
        assert!(new_schema.field_by_name("strict_col").is_some());
        assert!(new_schema.field_by_name("strict_col").unwrap().required);
    }

    #[tokio::test]
    async fn test_add_required_column_rejected_without_incompatible_flag() {
        // Verify that add_column with required + no default still fails
        // without allow_incompatible_changes.
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        let action = tx.update_schema().add_field(Arc::new(NestedField::required(
            0,
            "strict_col",
            Type::Primitive(PrimitiveType::String),
        )));

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject required column without default"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(err.to_string().contains("Incompatible change"));
    }

    #[tokio::test]
    async fn test_delete_struct_containing_identifier_field_fails() {
        // Bug fix: deleting a struct that transitively contains an identifier
        // field must be rejected (matches Java behavior).
        //
        // Build a table where "group" is a required struct containing
        // "group.key" which is an identifier field.
        let json = r#"{
            "format-version": 2,
            "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c9",
            "location": "s3://bucket/test/location",
            "last-sequence-number": 0,
            "last-updated-ms": 1602638573590,
            "last-column-id": 3,
            "current-schema-id": 0,
            "schemas": [
                {
                    "type": "struct",
                    "schema-id": 0,
                    "identifier-field-ids": [2],
                    "fields": [
                        {"id": 1, "name": "group", "required": true, "type": {
                            "type": "struct",
                            "fields": [
                                {"id": 2, "name": "key", "required": true, "type": "string"}
                            ]
                        }},
                        {"id": 3, "name": "value", "required": true, "type": "long"}
                    ]
                }
            ],
            "default-spec-id": 0,
            "partition-specs": [{"spec-id": 0, "fields": []}],
            "last-partition-id": 0,
            "default-sort-order-id": 0,
            "sort-orders": [{"order-id": 0, "fields": []}],
            "properties": {}
        }"#;

        let metadata: TableMetadata =
            serde_json::from_reader(BufReader::new(json.as_bytes())).unwrap();
        let table = Table::builder()
            .metadata(metadata)
            .identifier(TableIdent::from_strs(["test", "table"]).unwrap())
            .file_io(crate::io::FileIOBuilder::new("memory").build().unwrap())
            .metadata_location("s3://bucket/test/location/metadata/v1.metadata.json".to_string())
            .build()
            .unwrap();

        let tx = Transaction::new(&table);
        let action = tx.update_schema().delete_column("group");

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject deleting struct containing identifier field"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.to_string().contains("nested identifier field"),
            "error should mention nested identifier field, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_make_optional_after_removing_from_identifiers() {
        // Bug fix: if set_identifier_fields removes a field from identifiers
        // in the same update, make_column_optional should succeed.
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Base schema has identifier_field_ids: [1, 2] (x, y).
        // Remove y from identifiers, then make it optional.
        let action = tx
            .update_schema()
            .set_identifier_fields(vec!["x".to_string()])
            .make_column_optional("y");

        let result = Arc::new(action).commit(&table).await;
        assert!(
            result.is_ok(),
            "make_optional should succeed after removing from identifiers"
        );

        let mut action_commit = result.unwrap();
        let updates = action_commit.take_updates();
        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        let y = new_schema.field_by_name("y").unwrap();
        assert!(!y.required, "y should now be optional");
    }

    #[tokio::test]
    async fn test_set_identifier_fields_optional_ancestor_fails() {
        // Bug fix: setting an identifier field whose ancestor struct is
        // optional must be rejected (matches Java/Python behavior).
        let table = make_v2_table_with_nested();
        let tx = Transaction::new(&table);

        // "person" is optional, "person.age" is required.
        // Setting "person.age" as identifier should fail because "person" is optional.
        let action = tx
            .update_schema()
            .set_identifier_fields(vec!["person.age".to_string()]);

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should reject identifier field with optional ancestor"),
        };
        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(
            err.to_string().contains("ancestor field") && err.to_string().contains("is optional"),
            "error should mention optional ancestor, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_case_insensitive_delete() {
        // Case sensitivity fix: delete_column should respect case_sensitive flag.
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Delete "Z" (uppercase) with case_insensitive mode.
        let action = tx.update_schema().case_sensitive(false).delete_column("Z");

        let mut action_commit = Arc::new(action).commit(&table).await.unwrap();
        let updates = action_commit.take_updates();

        let new_schema = match &updates[0] {
            TableUpdate::AddSchema { schema } => schema,
            other => panic!("expected AddSchema, got {other:?}"),
        };

        assert!(
            new_schema.field_by_name("z").is_none(),
            "z should be deleted"
        );
    }

    #[tokio::test]
    async fn test_case_insensitive_add_conflict_detection() {
        // Case sensitivity fix: name conflict checks should respect case_sensitive flag.
        let table = make_v2_table();
        let tx = Transaction::new(&table);

        // Try to add "X" (uppercase) with case_insensitive mode — should conflict with "x".
        let action = tx
            .update_schema()
            .case_sensitive(false)
            .add_column("X", Type::Primitive(PrimitiveType::String));

        let err = match Arc::new(action).commit(&table).await {
            Err(e) => e,
            Ok(_) => panic!("should detect case-insensitive name conflict"),
        };
        assert!(
            err.to_string().contains("name already exists"),
            "should detect case-insensitive conflict, got: {err}"
        );
    }
}
