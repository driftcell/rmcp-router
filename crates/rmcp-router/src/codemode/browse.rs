//! Pure hierarchical browsing over a request's filtered catalog snapshot.

use std::collections::{BTreeMap, BTreeSet};

use crate::codemode::catalog::CatalogEntry;
use crate::codemode::config::{CodeModeConfig, normalize_group_key};
use crate::codemode::render::{BrowseSubgroupView, BrowseToolView, BrowseToolsView};
use crate::codemode::runtime::execution_policy_allows;
use crate::codemode::schema::sanitize_identifier;

pub(crate) enum BrowseOutcome<'a> {
    Inline {
        tools: Vec<&'a CatalogEntry>,
        prefix: Option<String>,
        group_description: Option<String>,
    },
    Flat(Vec<&'a CatalogEntry>),
    Level(BrowseToolsView),
}

pub(crate) fn entry_is_browsable(entry: &CatalogEntry, config: &CodeModeConfig) -> bool {
    entry.exposure.search
        && execution_policy_allows(entry.tool.annotations.as_ref(), &config.execution)
}

pub(crate) fn root_most_group_descriptions(
    descriptions: &BTreeMap<String, String>,
) -> Vec<(&str, &str)> {
    descriptions
        .iter()
        .filter(|(prefix, _)| {
            let segments = group_segments(prefix);
            !segments.is_empty()
                && !descriptions.keys().any(|candidate| {
                    let ancestor = group_segments(candidate);
                    !ancestor.is_empty()
                        && ancestor.len() < segments.len()
                        && segments.starts_with(&ancestor)
                })
        })
        .map(|(prefix, description)| (prefix.as_str(), description.as_str()))
        .collect()
}

pub(crate) fn browse<'a, I>(
    entries: I,
    raw_group: Option<&str>,
    limit: Option<usize>,
    group_summaries: &BTreeMap<String, String>,
    group_descriptions: &BTreeMap<String, String>,
    config: &CodeModeConfig,
) -> BrowseOutcome<'a>
where
    I: IntoIterator<Item = &'a CatalogEntry>,
{
    let root = sanitize_identifier(&config.namespace);
    let root_dot = format!("{root}.");
    let without_root = raw_group
        .map(str::trim)
        .and_then(|group| {
            if group.eq_ignore_ascii_case(&root) {
                Some("")
            } else if group.len() >= root_dot.len()
                && group.is_char_boundary(root_dot.len())
                && group[..root_dot.len()].eq_ignore_ascii_case(&root_dot)
            {
                Some(&group[root_dot.len()..])
            } else {
                None
            }
        })
        .unwrap_or_else(|| raw_group.unwrap_or_default().trim());
    let normalized = normalize_group_key(without_root);
    let pattern: Vec<String> =
        normalized.split('.').filter(|segment| !segment.is_empty()).map(str::to_string).collect();
    let is_glob = pattern.iter().any(|segment| segment.contains('*'));

    let mut matched: Vec<&CatalogEntry> = entries
        .into_iter()
        .filter(|entry| entry_is_browsable(entry, config))
        .filter(|entry| {
            let segments = tool_segments(entry);
            if is_glob {
                matches_glob_ci(segments, &pattern)
            } else {
                segments.len() >= pattern.len()
                    && segments.iter().zip(pattern.iter()).all(|(a, b)| a.eq_ignore_ascii_case(b))
            }
        })
        .collect();
    matched.sort_by(|left, right| {
        tool_segments(left)
            .cmp(tool_segments(right))
            .then_with(|| left.tool.name.cmp(&right.tool.name))
    });

    if matched.is_empty() {
        let prefix = (!pattern.is_empty()).then(|| pattern.join("."));
        let description = prefix.as_deref().and_then(|p| group_descriptions.get(p).cloned());
        return BrowseOutcome::Level(BrowseToolsView {
            prefix,
            description,
            total_tools: 0,
            subgroups: Vec::new(),
            tools: Vec::new(),
            total_entries: 0,
            displayed_entries: 0,
            search_tool_name: config.meta_tools.search_tool_name.clone(),
        });
    }

    let canonical_pattern: Vec<String> = if !is_glob && !pattern.is_empty() {
        tool_segments(matched[0])[..pattern.len()].to_vec()
    } else {
        pattern.clone()
    };

    if config.browse_inline_limit > 0 && matched.len() <= config.browse_inline_limit {
        let is_exact_tool = matched.len() == 1
            && tool_segments(matched[0]).len() == pattern.len()
            && tool_segments(matched[0])
                .iter()
                .zip(pattern.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b));
        let (prefix, group_description) = if !is_glob && !pattern.is_empty() && !is_exact_tool {
            let collapsed = collapse_prefix(&canonical_pattern, &matched);
            let collapsed_key = collapsed.join(".");
            let desc =
                lookup_collapsed_metadata(&collapsed, pattern.len().max(1), group_descriptions);
            (Some(collapsed_key), desc)
        } else {
            (None, None)
        };
        return BrowseOutcome::Inline { tools: matched, prefix, group_description };
    }
    if is_glob {
        return BrowseOutcome::Flat(matched);
    }

    let collapsed = collapse_prefix(&canonical_pattern, &matched);
    BrowseOutcome::Level(build_level(
        collapsed,
        &canonical_pattern,
        &matched,
        limit,
        group_summaries,
        group_descriptions,
        config,
    ))
}

fn group_segments(value: &str) -> Vec<&str> {
    value.split('.').filter(|segment| !segment.is_empty()).collect()
}

fn tool_segments(entry: &CatalogEntry) -> &[String] {
    entry.path_segments.get(1..).unwrap_or_default()
}

pub(crate) fn matches_glob_ci(tool: &[String], pattern: &[String]) -> bool {
    pattern.len() <= tool.len()
        && pattern.iter().zip(&tool[..pattern.len()]).all(|(pattern, segment)| {
            segment_matches(&pattern.to_ascii_lowercase(), &segment.to_ascii_lowercase())
        })
}

pub(crate) fn segment_matches(pattern: &str, segment: &str) -> bool {
    let text: Vec<char> = segment.chars().collect();
    let mut previous = vec![false; text.len() + 1];
    previous[0] = true;

    for token in pattern.chars() {
        let mut current = vec![false; text.len() + 1];
        if token == '*' {
            current[0] = previous[0];
            for index in 1..=text.len() {
                current[index] = previous[index] || current[index - 1];
            }
        } else {
            for index in 1..=text.len() {
                current[index] = previous[index - 1] && token == text[index - 1];
            }
        }
        previous = current;
    }
    previous[text.len()]
}

fn collapse_prefix(prefix: &[String], matched: &[&CatalogEntry]) -> Vec<String> {
    let mut collapsed = prefix.to_vec();
    loop {
        if matched.iter().any(|entry| tool_segments(entry).len() == collapsed.len()) {
            break;
        }
        let next: BTreeSet<&str> = matched
            .iter()
            .filter_map(|entry| tool_segments(entry).get(collapsed.len()))
            .map(String::as_str)
            .collect();
        if next.len() != 1 {
            break;
        }
        let segment = next.first().expect("one next segment");
        let candidate_len = collapsed.len() + 1;
        if matched.iter().any(|entry| tool_segments(entry).len() == candidate_len) {
            break;
        }
        collapsed.push((*segment).to_string());
    }
    collapsed
}

fn build_level(
    prefix: Vec<String>,
    raw_prefix: &[String],
    matched: &[&CatalogEntry],
    limit: Option<usize>,
    group_summaries: &BTreeMap<String, String>,
    group_descriptions: &BTreeMap<String, String>,
    config: &CodeModeConfig,
) -> BrowseToolsView {
    let mut children: BTreeMap<Vec<String>, Vec<&CatalogEntry>> = BTreeMap::new();
    let mut direct = Vec::new();

    for entry in matched {
        let segments = tool_segments(entry);
        if segments.len() == prefix.len() {
            direct.push(*entry);
        } else if segments.len() > prefix.len() {
            let child_prefix = segments[..=prefix.len()].to_vec();
            children.entry(child_prefix).or_default().push(*entry);
        }
    }

    let mut subgroups = Vec::new();
    let root = sanitize_identifier(&config.namespace);
    let qualify_root = raw_prefix.is_empty()
        && prefix.first().is_some_and(|segment| segment.eq_ignore_ascii_case(&root));
    let display_path = |segments: &[String]| {
        let path = segments.join(".");
        if qualify_root { format!("{root}.{path}") } else { path }
    };
    for (child_prefix, members) in children {
        for entry in &members {
            if tool_segments(entry).len() == child_prefix.len() {
                direct.push(*entry);
            }
        }
        if !members.iter().any(|entry| tool_segments(entry).len() > child_prefix.len()) {
            continue;
        }

        let collapsed = collapse_prefix(&child_prefix, &members);
        let count =
            members.iter().filter(|entry| tool_segments(entry).len() > collapsed.len()).count();
        let child_names: BTreeSet<&str> = members
            .iter()
            .filter_map(|entry| tool_segments(entry).get(collapsed.len()))
            .map(String::as_str)
            .collect();
        let children_preview: Vec<String> =
            child_names.iter().take(5).map(|name| (*name).to_string()).collect();
        let path = display_path(&collapsed);
        let summary = lookup_collapsed_metadata(&collapsed, child_prefix.len(), group_summaries);
        subgroups.push(BrowseSubgroupView {
            summary,
            path,
            count,
            remaining_children: child_names.len().saturating_sub(children_preview.len()),
            children_preview,
        });
    }

    subgroups.sort_by(|left, right| left.path.cmp(&right.path));
    direct.sort_by(|left, right| {
        tool_segments(left)
            .cmp(tool_segments(right))
            .then_with(|| left.tool.name.cmp(&right.tool.name))
    });
    let tools: Vec<BrowseToolView> = direct
        .into_iter()
        .map(|entry| BrowseToolView {
            name: display_path(tool_segments(entry)),
            description: first_sentence(entry),
        })
        .collect();

    let total_entries = subgroups.len() + tools.len();
    let max_entries = config.browse_max_entries.max(config.search.max_limit).max(1);
    let limit = limit.unwrap_or(config.browse_max_entries).clamp(1, max_entries);
    let subgroup_count = subgroups.len().min(limit);
    let tool_count = tools.len().min(limit.saturating_sub(subgroup_count));
    let displayed_entries = subgroup_count + tool_count;
    let description =
        lookup_collapsed_metadata(&prefix, raw_prefix.len().max(1), group_descriptions);
    let prefix = (!prefix.is_empty()).then(|| display_path(&prefix));

    BrowseToolsView {
        prefix,
        description,
        total_tools: matched.len(),
        subgroups: subgroups.into_iter().take(subgroup_count).collect(),
        tools: tools.into_iter().take(tool_count).collect(),
        total_entries,
        displayed_entries,
        search_tool_name: config.meta_tools.search_tool_name.clone(),
    }
}

fn lookup_collapsed_metadata(
    collapsed: &[String],
    min_len: usize,
    map: &BTreeMap<String, String>,
) -> Option<String> {
    if collapsed.is_empty() {
        return None;
    }
    let floor = min_len.max(1).min(collapsed.len());
    for len in (floor..=collapsed.len()).rev() {
        let key = collapsed[..len].join(".");
        if let Some(val) = map.get(&key) {
            return Some(val.clone());
        }
    }
    None
}

fn first_sentence(entry: &CatalogEntry) -> String {
    let description = entry
        .tool
        .description
        .as_deref()
        .map(|value| value.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "(no description)".to_string());
    let sentence_end = crate::manifest::find_sentence_end(&description);
    let sentence = &description[..sentence_end];
    if sentence.chars().count() <= 100 {
        sentence.to_string()
    } else {
        let mut truncated: String = sentence.chars().take(99).collect();
        truncated.push('…');
        truncated
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rmcp::model::{JsonObject, Tool, ToolAnnotations};

    use super::*;
    use crate::Exposure;

    fn entry(name: &str, description: &str) -> CatalogEntry {
        entry_with(name, description, Exposure::CODE_MODE_ONLY, None)
    }

    fn entry_with(
        name: &str,
        description: &str,
        exposure: Exposure,
        annotations: Option<ToolAnnotations>,
    ) -> CatalogEntry {
        let segments: Vec<String> = name.split('.').map(str::to_string).collect();
        let mut path_segments = vec!["tools".to_string()];
        path_segments.extend(segments.iter().cloned());
        let mut tool =
            Tool::new(name.to_string(), description.to_string(), Arc::new(JsonObject::new()));
        if let Some(annotations) = annotations {
            tool = tool.annotate(annotations);
        }
        CatalogEntry {
            tool,
            exposure,
            path_segments,
            js_path: format!("tools.{name}"),
            group_segments: segments[..segments.len() - 1].to_vec(),
            annotation_badges: Vec::new(),
        }
    }

    fn no_inline_config() -> CodeModeConfig {
        CodeModeConfig::builder().browse_inline_limit(0).build()
    }

    fn level(outcome: BrowseOutcome<'_>) -> BrowseToolsView {
        match outcome {
            BrowseOutcome::Level(view) => view,
            BrowseOutcome::Inline { tools, .. } => {
                panic!("expected level, got {} inline tools", tools.len())
            }
            BrowseOutcome::Flat(tools) => panic!("expected level, got {} flat tools", tools.len()),
        }
    }

    fn read_only() -> ToolAnnotations {
        let mut annotations = ToolAnnotations::new();
        annotations.read_only_hint = Some(true);
        annotations
    }

    #[test]
    fn normalizes_trailing_group_syntax() {
        assert_eq!(normalize_group_key("github.*"), "github");
        assert_eq!(normalize_group_key("github.**"), "github");
        assert_eq!(normalize_group_key("github/"), "github");
        assert_eq!(normalize_group_key("github.*.create"), "github.*.create");
        assert_eq!(normalize_group_key("*"), "");
        assert_eq!(normalize_group_key("."), "");
        assert_eq!(normalize_group_key("github.*.lis*"), "github.*.lis*");
    }

    #[test]
    fn segment_globs_do_not_cross_namespace_boundaries() {
        assert!(segment_matches("git*", "github"));
        assert!(segment_matches("*", "pr"));
        assert!(!segment_matches("pr", "project"));
    }

    #[test]
    fn root_nested_and_multilevel_prefixes_use_segment_boundaries() {
        let entries = [
            entry("github.pr.create", "Create"),
            entry("github.pr.list", "List"),
            entry("github.pr.review", "Review"),
            entry("github.project.list", "Projects"),
            entry("github.repo.get", "Get"),
            entry("github.repo.list_tags", "Tags"),
            entry("gmail.send", "Send"),
        ];
        let config = no_inline_config();
        let empty = BTreeMap::new();

        let root = level(browse(entries.iter(), None, None, &empty, &empty, &config));
        assert_eq!(root.prefix, None);
        assert_eq!(root.total_tools, 7);
        let explicit_root =
            level(browse(entries.iter(), Some("tools."), None, &empty, &empty, &config));
        assert_eq!(explicit_root.total_tools, 7);
        let github = root.subgroups.iter().find(|group| group.path == "github").unwrap();
        assert_eq!(github.count, 6);
        assert_eq!(github.children_preview, ["pr", "project", "repo"]);

        for raw_group in ["github.pr", "github.pr.*", "github.pr.**"] {
            let nested =
                level(browse(entries.iter(), Some(raw_group), None, &empty, &empty, &config));
            assert_eq!(nested.prefix.as_deref(), Some("github.pr"));
            assert_eq!(nested.total_tools, 3);
            assert!(nested.tools.iter().all(|tool| tool.name.starts_with("github.pr.")));
            assert!(!nested.tools.iter().any(|tool| tool.name.contains("project")));
        }

        let github = level(browse(entries.iter(), Some("github.*"), None, &empty, &empty, &config));
        assert_eq!(github.total_tools, 6);
        assert!(github.subgroups.iter().any(|group| group.path == "github.project"));
    }

    #[test]
    fn root_subgroup_paths_remain_usable_when_they_match_the_namespace() {
        let entries = [entry("tools.alpha", "Alpha"), entry("tools.alpha.one", "One")];
        let config = no_inline_config();
        let empty = BTreeMap::new();
        let root = level(browse(entries.iter(), None, None, &empty, &empty, &config));
        assert_eq!(root.subgroups[0].path, "tools.tools.alpha");

        let displayed = root.subgroups[0].path.clone();
        let nested = level(browse(entries.iter(), Some(&displayed), None, &empty, &empty, &config));
        assert_eq!(nested.total_tools, 2);
    }

    #[test]
    fn inline_short_circuit_handles_small_groups_and_exact_tools() {
        let entries = [entry("a.b.c", "One"), entry("a.b.d", "Two")];
        let default = CodeModeConfig::default();
        let empty = BTreeMap::new();
        let descriptions =
            BTreeMap::from([("a.b".to_string(), "Detailed guidance for a.b".to_string())]);

        match browse(entries.iter(), Some("a.b.*"), None, &empty, &descriptions, &default) {
            BrowseOutcome::Inline { tools, prefix, group_description } => {
                assert_eq!(tools.len(), 2);
                assert_eq!(prefix.as_deref(), Some("a.b"));
                assert_eq!(group_description.as_deref(), Some("Detailed guidance for a.b"));
            }
            _ => panic!("small group should inline"),
        }
        match browse(entries.iter(), Some("a.b.c"), None, &empty, &descriptions, &default) {
            BrowseOutcome::Inline { tools, prefix, group_description } => {
                assert_eq!(tools[0].tool.name.as_ref(), "a.b.c");
                assert_eq!(prefix, None);
                assert_eq!(group_description, None);
            }
            _ => panic!("exact tool should inline"),
        }

        let glob_entries = [entry("github.pr.create", "Create")];
        match browse(glob_entries.iter(), Some("*.pr"), None, &empty, &empty, &default) {
            BrowseOutcome::Inline { tools, .. } => assert_eq!(tools.len(), 1),
            _ => panic!("small glob match should inline"),
        }

        let disabled = no_inline_config();
        let view = level(browse(entries.iter(), Some("a.b.c"), None, &empty, &empty, &disabled));
        assert_eq!(view.total_tools, 1);
        assert_eq!(view.tools[0].name, "a.b.c");
    }

    #[test]
    fn mixed_case_sibling_subgroups_keep_their_own_paths_and_metadata() {
        let entries = [
            entry("Foo.x.a", "A"),
            entry("Foo.x.c", "C"),
            entry("foo.y.b", "B"),
            entry("foo.y.d", "D"),
        ];
        let summaries = BTreeMap::from([
            ("Foo.x".to_string(), "Upper branch".to_string()),
            ("foo.y".to_string(), "Lower branch".to_string()),
        ]);
        let empty = BTreeMap::new();
        let config = no_inline_config();

        let view = level(browse(entries.iter(), Some("foo"), None, &summaries, &empty, &config));
        let upper = view.subgroups.iter().find(|group| group.path == "Foo.x").expect("Foo.x");
        let lower = view.subgroups.iter().find(|group| group.path == "foo.y").expect("foo.y");
        assert_eq!(upper.summary.as_deref(), Some("Upper branch"));
        assert_eq!(lower.summary.as_deref(), Some("Lower branch"));
        assert!(!view.subgroups.iter().any(|group| group.path == "Foo.y"));
    }

    #[test]
    fn radix_collapses_requested_and_child_prefix_chains() {
        let entries = [
            entry("a.b.c.one", "One"),
            entry("a.b.c.two", "Two"),
            entry("github.pr.create", "Create"),
            entry("github.pr.list", "List"),
            entry("github.branch.rule.create", "Create"),
            entry("github.branch.rule.list", "List"),
            entry("github.branch.rule.update", "Update"),
        ];
        let config = CodeModeConfig::builder().browse_inline_limit(0).build();
        let summaries = BTreeMap::from([(
            normalize_group_key("github.branch.rule.*"),
            "Branch protection rules".to_string(),
        )]);
        let descriptions = BTreeMap::from([(
            normalize_group_key("github.branch.rule.*"),
            "Full branch protection ruleset guidance and prerequisites.".to_string(),
        )]);

        let collapsed =
            level(browse(entries.iter(), Some("a"), None, &summaries, &descriptions, &config));
        assert_eq!(collapsed.prefix.as_deref(), Some("a.b.c"));
        assert_eq!(collapsed.tools.len(), 2);

        let github =
            level(browse(entries.iter(), Some("github"), None, &summaries, &descriptions, &config));
        let branch = github
            .subgroups
            .iter()
            .find(|group| group.path == "github.branch.rule")
            .expect("collapsed branch subgroup");
        assert_eq!(branch.count, 3);
        assert_eq!(branch.summary.as_deref(), Some("Branch protection rules"));
        assert_eq!(branch.children_preview, ["create", "list", "update"]);

        let deep = level(browse(
            entries.iter(),
            Some("github.branch.rule.*"),
            None,
            &summaries,
            &descriptions,
            &config,
        ));
        assert_eq!(deep.prefix.as_deref(), Some("github.branch.rule"));
        assert_eq!(
            deep.description.as_deref(),
            Some("Full branch protection ruleset guidance and prerequisites.")
        );
        assert_eq!(deep.total_tools, 3);
    }

    #[test]
    fn leaf_and_parent_at_the_same_segment_are_both_preserved() {
        let entries = [entry("a.b", "Leaf"), entry("a.b.c", "Child C"), entry("a.b.d", "Child D")];
        let config = no_inline_config();
        let empty = BTreeMap::new();
        let view = level(browse(entries.iter(), Some("a"), None, &empty, &empty, &config));
        assert_eq!(view.subgroups[0].path, "a.b");
        assert_eq!(view.subgroups[0].count, 2);
        assert_eq!(view.tools.len(), 1);
        assert_eq!(view.tools[0].name, "a.b");
    }

    #[test]
    fn descriptions_previews_and_cjk_truncation_are_deterministic() {
        let mut entries: Vec<CatalogEntry> = ["create", "merge", "list", "review", "diff", "close"]
            .into_iter()
            .map(|action| entry(&format!("github.pr.{action}"), action))
            .collect();
        entries.push(entry("github.repo.get", "Get"));
        entries.push(entry("catalog.warehouse.list", &"测".repeat(120)));
        let config = CodeModeConfig::builder().browse_inline_limit(0).build();
        let summaries =
            BTreeMap::from([("github.pr".to_string(), "Pull request operations".to_string())]);
        let empty = BTreeMap::new();

        let github =
            level(browse(entries.iter(), Some("github"), None, &summaries, &empty, &config));
        let pr = github.subgroups.iter().find(|group| group.path == "github.pr").unwrap();
        assert_eq!(pr.summary.as_deref(), Some("Pull request operations"));
        assert_eq!(pr.children_preview.len(), 5);
        assert_eq!(pr.remaining_children, 1);

        let catalog =
            level(browse(entries.iter(), Some("catalog.warehouse"), None, &empty, &empty, &config));
        let description = &catalog.tools[0].description;
        assert!(description.ends_with('…'));
        assert_eq!(description.chars().count(), 100);
        assert!(!description.contains('\u{fffd}'));
    }

    #[test]
    fn glob_empty_matches_and_entry_limits_have_recovery_paths() {
        let entries = [
            entry("github.pr.create", "Create"),
            entry("gitlab.pr.list", "List"),
            entry("github.repo.get", "Get"),
            entry("root_tool", "Root"),
        ];
        let config = CodeModeConfig::builder().browse_inline_limit(0).browse_max_entries(2).build();
        let empty = BTreeMap::new();

        match browse(entries.iter(), Some("*.pr"), None, &empty, &empty, &config) {
            BrowseOutcome::Flat(tools) => {
                assert_eq!(tools.len(), 2);
                assert!(tools.iter().all(|entry| tool_segments(entry)[1] == "pr"));
            }
            _ => panic!("mid-string glob should render a flat list"),
        }
        match browse(entries.iter(), Some("github.*.create"), None, &empty, &empty, &config) {
            BrowseOutcome::Flat(tools) => assert_eq!(tools.len(), 1),
            _ => panic!("full-path glob should render a flat list"),
        }

        let missing = level(browse(entries.iter(), Some("missing"), None, &empty, &empty, &config));
        assert_eq!(missing.total_tools, 0);
        assert_eq!(missing.prefix.as_deref(), Some("missing"));

        let limited = level(browse(entries.iter(), None, None, &empty, &empty, &config));
        assert_eq!(limited.displayed_entries, 2);
        assert_eq!(limited.total_entries, 3);
        assert_eq!(limited.subgroups.len(), 2);
        assert!(limited.tools.is_empty());
        let explicit = level(browse(entries.iter(), None, Some(3), &empty, &empty, &config));
        assert_eq!(explicit.displayed_entries, 3);
    }

    #[test]
    fn exposure_and_annotation_policies_filter_counts_and_previews() {
        let entries = [
            entry_with("safe.group.read", "Read", Exposure::CODE_MODE_ONLY, Some(read_only())),
            entry("safe.group.write", "Write"),
            entry_with("direct.group.visible", "Direct", Exposure::DIRECT, Some(read_only())),
            entry_with(
                "internal.group.secret",
                "Secret",
                Exposure::INTERNAL_CODE_ONLY,
                Some(read_only()),
            ),
        ];
        let empty = BTreeMap::new();
        let deny = CodeModeConfig::builder()
            .browse_inline_limit(0)
            .execution(
                crate::codemode::config::ExecutionConfig::builder().deny_destructive(true).build(),
            )
            .build();
        let view = level(browse(entries.iter(), None, None, &empty, &empty, &deny));
        assert_eq!(view.total_tools, 1);
        assert_eq!(view.tools[0].name, "safe.group.read");
        assert!(!view.subgroups.iter().any(|group| group.path.contains("direct")));

        let read_only = CodeModeConfig::builder()
            .browse_inline_limit(0)
            .execution(
                crate::codemode::config::ExecutionConfig::builder().read_only_only(true).build(),
            )
            .build();
        let view = level(browse(entries.iter(), None, None, &empty, &empty, &read_only));
        assert_eq!(view.total_tools, 1);
        assert_eq!(view.tools[0].name, "safe.group.read");
    }

    #[test]
    fn l0_descriptions_keep_only_root_most_segment_prefixes() {
        let descriptions = BTreeMap::from([
            ("github".to_string(), "GitHub".to_string()),
            ("github.pr".to_string(), "PRs".to_string()),
            ("github.branch.rule".to_string(), "Rules".to_string()),
            ("gitlab.pr".to_string(), "GitLab PRs".to_string()),
            ("gitlab.project".to_string(), "GitLab projects".to_string()),
        ]);
        let roots = root_most_group_descriptions(&descriptions);
        assert_eq!(
            roots.into_iter().map(|(prefix, _)| prefix).collect::<Vec<_>>(),
            ["github", "gitlab.pr", "gitlab.project"]
        );
    }

    #[test]
    fn fuzz_browse_and_globs_never_panic_and_respect_limits() {
        let mut seed: u64 = 0xBEEF_1234_ABCD_EF01;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let seg_pool = ["github", "ops", "deploy", "v1", "中文", "pr", "issue", "list", "get", "a"];
        let glob_pool = [
            "*",
            "**",
            "github.*",
            "*.list",
            "ops.deploy.*",
            "*.*",
            "中文.*",
            "no_match*",
            "",
            ".*.",
        ];
        let empty = BTreeMap::new();

        for case in 0..200 {
            let tool_count = 1 + (next() as usize % 20);
            let mut entries = Vec::with_capacity(tool_count);
            for t in 0..tool_count {
                let depth = 1 + (next() as usize % 4);
                let mut segs = Vec::with_capacity(depth + 1);
                for _ in 0..depth {
                    segs.push(seg_pool[(next() as usize) % seg_pool.len()].to_string());
                }
                segs.push(format!("fn_{t}"));
                entries.push(entry(&segs.join("."), &format!("Desc for tool {t} 中文描述")));
            }

            let config = CodeModeConfig::builder().browse_max_entries(1 + (case % 8)).build();
            let query_group = if case % 3 == 0 {
                None
            } else {
                Some(glob_pool[(next() as usize) % glob_pool.len()])
            };
            let limit = Some(1 + (case % 6));

            let out1 = browse(entries.iter(), query_group, limit, &empty, &empty, &config);
            let out2 = browse(entries.iter(), query_group, limit, &empty, &empty, &config);
            assert_eq!(
                std::mem::discriminant(&out1),
                std::mem::discriminant(&out2),
                "non-deterministic browse outcome on case {case}"
            );
            if let BrowseOutcome::Level(view) = out1 {
                assert!(view.displayed_entries <= view.total_entries);
                assert!(view.tools.len() <= view.total_tools);
            }
        }
    }
}
