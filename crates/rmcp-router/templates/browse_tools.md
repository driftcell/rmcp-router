{%- if let Some(p) = prefix -%}
## Group: `{{ p }}` ({{ total_tools }} tools)
{%- else -%}
## Tool Groups ({{ total_tools }} tools)
{%- endif %}
{%- if let Some(desc) = description %}

{{ desc }}
{%- endif %}
{% if total_tools == 0 %}
{% if let Some(p) = prefix %}
No visible tools exist under `{{ p }}`.
{%- else %}
No visible tools are available.
{%- endif %} Call `{{ search_tool_name }}` without `query` or `group` to view top-level groups.
{%- else -%}
{%- if !subgroups.is_empty() %}
### Subgroups
{% for group in subgroups -%}
- `{{ group.path }}` ({{ group.count }})
{%- if let Some(summary) = group.summary %} — {{ summary }}{% endif %}
{%- if !group.children_preview.is_empty() || group.remaining_children > 0 -%}
{%- if group.summary.is_some() %} ({% else %}: {% endif -%}
{%- for (index, child) in group.children_preview.iter().enumerate() -%}
{%- if index > 0 %}, {% endif %}`{{ child }}`
{%- endfor -%}
{%- if group.remaining_children > 0 %}{% if !group.children_preview.is_empty() %}, {% endif %}+{{ group.remaining_children }}{% endif -%}
{%- if group.summary.is_some() %}){% endif %}
{%- endif %}
{% endfor -%}
{%- endif %}
{%- if !tools.is_empty() %}
### Tools
{% for tool in tools -%}
- `{{ tool.name }}` — {{ tool.description }}
{% endfor -%}
{%- endif %}
{% if displayed_entries < total_entries -%}
{%- if let Some(p) = prefix -%}
Showing {{ displayed_entries }} of {{ total_entries }} entries under "{{ p }}". Pass query to search or narrow group.
{%- else -%}
Showing {{ displayed_entries }} of {{ total_entries }} entries at the root. Pass query to search or narrow group.
{%- endif -%}
{%- else -%}
Next step: call `{{ search_tool_name }}` with `group: "..."` to drill down, or provide `query` to search.
{%- endif -%}
{%- endif -%}