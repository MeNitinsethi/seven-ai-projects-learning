"""Project 7 - Zero-Code App Builder.

Prompt -> app schema -> one self-contained HTML/CSS/JS file.

Python standard library only. No APIs, no network, no backend.

Honest scope: this is a deterministic template-and-rules generator, not
a language model and not a hosting platform. It builds single-user,
single-device CRUD apps whose data lives in the browser's localStorage.
Requests that need accounts, payments, a server database, sync, or
deployment are refused with an explanation instead of being faked.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

# --------------------------------------------------------------------------
# Templates: entity, default fields, default features.
# Field types: text, number, date, select, checkbox, textarea, email, url.
# --------------------------------------------------------------------------

def _f(name, label, type_="text", required=False, options=None):
    field = {"name": name, "label": label, "type": type_, "required": required}
    if options:
        field["options"] = options
    return field


TEMPLATES = {
    "expense": {
        "title": "Expense Tracker", "entity": "expense", "plural": "expenses",
        "keywords": ["expense", "spending", "budget", "money spent", "costs"],
        "fields": [
            _f("title", "Title", "text", True),
            _f("amount", "Amount", "number", True),
            _f("category", "Category", "select", True,
               ["Food", "Travel", "Bills", "Shopping", "Health", "Other"]),
            _f("date", "Date", "date", True),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats", "export"],
    },
    "habit": {
        "title": "Habit Tracker", "entity": "habit", "plural": "habits",
        "keywords": ["habit", "routine", "streak", "daily practice"],
        "fields": [
            _f("name", "Habit name", "text", True),
            _f("frequency", "Frequency", "select", True,
               ["Daily", "Weekdays", "Weekly"]),
            _f("target", "Target per week", "number"),
            _f("done_today", "Done today", "checkbox"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "stats"],
    },
    "inventory": {
        "title": "Inventory Manager", "entity": "item", "plural": "items",
        "keywords": ["inventory", "stock", "warehouse", "supplies"],
        "fields": [
            _f("name", "Item name", "text", True),
            _f("quantity", "Quantity", "number", True),
            _f("price", "Unit price", "number"),
            _f("category", "Category", "select", False,
               ["General", "Electronics", "Furniture", "Consumables", "Other"]),
            _f("location", "Location", "text"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats", "export"],
    },
    "notes": {
        "title": "Notes App", "entity": "note", "plural": "notes",
        "keywords": ["notes", "note taking", "journal", "diary", "memo"],
        "fields": [
            _f("title", "Title", "text", True),
            _f("body", "Body", "textarea", True),
            _f("tag", "Tag", "text"),
            _f("pinned", "Pinned", "checkbox"),
        ],
        "features": ["crud", "search", "filter", "sort"],
    },
    "task": {
        "title": "Task Tracker", "entity": "task", "plural": "tasks",
        "keywords": ["task", "todo", "to-do", "to do", "checklist", "project tasks"],
        "fields": [
            _f("title", "Task", "text", True),
            _f("status", "Status", "select", True,
               ["To do", "In progress", "Done"]),
            _f("priority", "Priority", "select", False,
               ["Low", "Medium", "High"]),
            _f("due_date", "Due date", "date"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats"],
    },
    "workout": {
        "title": "Workout Log", "entity": "workout", "plural": "workouts",
        "keywords": ["workout", "exercise", "gym", "training log", "fitness"],
        "fields": [
            _f("exercise", "Exercise", "text", True),
            _f("sets", "Sets", "number"),
            _f("reps", "Reps", "number"),
            _f("weight", "Weight (kg)", "number"),
            _f("date", "Date", "date", True),
        ],
        "features": ["crud", "search", "sort", "stats", "export"],
    },
    "book": {
        "title": "Reading List", "entity": "book", "plural": "books",
        "keywords": ["book", "reading list", "library", "novel"],
        "fields": [
            _f("title", "Title", "text", True),
            _f("author", "Author", "text"),
            _f("status", "Status", "select", True,
               ["Want to read", "Reading", "Finished"]),
            _f("rating", "Rating (1-5)", "number"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats"],
    },
    "contact": {
        "title": "Contact Book", "entity": "contact", "plural": "contacts",
        "keywords": ["contact", "address book", "people directory"],
        "fields": [
            _f("name", "Name", "text", True),
            _f("email", "Email", "email"),
            _f("phone", "Phone", "text"),
            _f("company", "Company", "text"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "sort", "export"],
    },
    "recipe": {
        "title": "Recipe Box", "entity": "recipe", "plural": "recipes",
        "keywords": ["recipe", "cooking", "meal planner", "meals"],
        "fields": [
            _f("name", "Recipe name", "text", True),
            _f("ingredients", "Ingredients", "textarea", True),
            _f("minutes", "Minutes", "number"),
            _f("difficulty", "Difficulty", "select", False,
               ["Easy", "Medium", "Hard"]),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort"],
    },
    "job": {
        "title": "Job Application Tracker", "entity": "application",
        "plural": "applications",
        "keywords": ["job application", "job hunt", "applications tracker",
                     "interview tracker"],
        "fields": [
            _f("company", "Company", "text", True),
            _f("role", "Role", "text", True),
            _f("status", "Status", "select", True,
               ["Applied", "Interview", "Offer", "Rejected"]),
            _f("applied_date", "Applied date", "date"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats", "export"],
    },
    "plant": {
        "title": "Plant Care Tracker", "entity": "plant", "plural": "plants",
        "keywords": ["plant", "garden", "watering"],
        "fields": [
            _f("name", "Plant name", "text", True),
            _f("location", "Location", "text"),
            _f("water_every_days", "Water every (days)", "number"),
            _f("last_watered", "Last watered", "date"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "sort", "stats"],
    },
    "subscription": {
        "title": "Subscription Tracker", "entity": "subscription",
        "plural": "subscriptions",
        "keywords": ["subscription", "recurring bills", "memberships"],
        "fields": [
            _f("name", "Service", "text", True),
            _f("amount", "Amount", "number", True),
            _f("cycle", "Billing cycle", "select", True,
               ["Monthly", "Yearly", "Weekly"]),
            _f("renewal_date", "Renewal date", "date"),
            _f("active", "Active", "checkbox"),
        ],
        "features": ["crud", "search", "filter", "sort", "stats", "export"],
    },
    "tracker": {
        "title": "Tracker", "entity": "record", "plural": "records",
        "keywords": ["tracker", "track", "log", "manage", "organise",
                     "organize", "list"],
        "fields": [
            _f("title", "Title", "text", True),
            _f("status", "Status", "select", False,
               ["Open", "In progress", "Done"]),
            _f("date", "Date", "date"),
            _f("notes", "Notes", "textarea"),
        ],
        "features": ["crud", "search", "filter", "sort"],
    },
}

THEMES = {
    "blue":   {"primary": "#2563eb", "accent": "#dbeafe", "bg": "#f6f8fc"},
    "green":  {"primary": "#15803d", "accent": "#dcfce7", "bg": "#f5faf6"},
    "purple": {"primary": "#7c3aed", "accent": "#ede9fe", "bg": "#f8f6fd"},
    "orange": {"primary": "#ea580c", "accent": "#ffedd5", "bg": "#fdf8f3"},
    "teal":   {"primary": "#0f766e", "accent": "#ccfbf1", "bg": "#f3faf9"},
    "pink":   {"primary": "#db2777", "accent": "#fce7f3", "bg": "#fdf5f9"},
    "red":    {"primary": "#dc2626", "accent": "#fee2e2", "bg": "#fdf5f5"},
    "dark":   {"primary": "#38bdf8", "accent": "#1e293b", "bg": "#0f172a"},
}

FEATURE_KEYWORDS = {
    "search": ["search", "find records", "look up"],
    "filter": ["filter", "by category", "by status"],
    "sort": ["sort", "order by", "ordering"],
    "stats": ["stats", "statistics", "dashboard", "chart", "totals",
              "total ", "summary", "analytics"],
    "export": ["export", "csv", "download", "backup"],
    "dark_mode": ["dark mode", "dark theme", "night mode"],
}

UNSUPPORTED = {
    "accounts / login": ["login", "log in", "sign up", "signup",
                         "user accounts", "authentication", "password"],
    "payments": ["payment", "checkout", "stripe", "pay online",
                 "accept cards", "billing customers"],
    "backend / sync": ["backend", "server database", "cloud sync",
                       "sync across", "multi-user", "multi user",
                       "real-time", "realtime", "live chat",
                       "shared with my team", "api integration"],
    "deployment": ["deploy", "publish online", "host it", "custom domain"],
    "mobile app store": ["ios app", "android app", "app store",
                         "play store"],
}

VAGUE = {"app", "an app", "make an app", "build an app", "something",
         "something cool", "a website", "website", "tool", "platform"}


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "app"


def _infer_field_type(name):
    n = name.lower()
    if "email" in n:
        return "email"
    if "url" in n or "link" in n or "website" in n:
        return "url"
    if "date" in n or n.endswith("_on") or "deadline" in n:
        return "date"
    if any(k in n for k in ("amount", "price", "cost", "quantity", "qty",
                            "count", "age", "rating", "score", "weight",
                            "hours", "minutes", "number of")):
        return "number"
    if n.startswith(("is_", "has_", "done", "active", "pinned", "paid")):
        return "checkbox"
    if any(k in n for k in ("notes", "description", "body", "details",
                            "comment")):
        return "textarea"
    if "status" in n:
        return "select"
    if "category" in n or "type" in n:
        return "select"
    return "text"


def _custom_fields(prompt):
    """Extract 'with fields a, b and c' style field lists, if present."""
    m = re.search(r"(?:with fields|fields:|columns:|tracking)\s+([^.;]+)",
                  prompt, re.I)
    if not m:
        return []
    raw = m.group(1)
    raw = re.split(r"\b(?:and (?:a |an )?(?:search|filter|sort|export|"
                   r"dark|stats|dashboard))\b", raw)[0]
    parts = [p.strip(" .") for p in re.split(r",|\band\b", raw) if p.strip()]
    fields = []
    for part in parts[:10]:
        part = re.sub(r"^(a|an|the)\s+", "", part.strip())
        if not part or len(part.split()) > 4:
            continue
        name = _slug(part).replace("-", "_")
        type_ = _infer_field_type(part)
        options = None
        if type_ == "select":
            options = (["Open", "In progress", "Done"] if "status" in part
                       else ["General", "Other"])
        fields.append(_f(name, part.title(), type_,
                         required=(len(fields) == 0), options=options))
    return fields if len(fields) >= 2 else []


def parse_prompt(prompt):
    """Turn a plain-language prompt into an app schema (or a refusal)."""
    text = (prompt or "").strip()
    low = " " + text.lower() + " "

    unsupported = [label for label, keys in UNSUPPORTED.items()
                   if any(k in low for k in keys)]
    if unsupported:
        return {
            "status": "unsupported",
            "prompt": text,
            "unsupported": unsupported,
            "message": (
                "This builder makes single-user apps that store data in "
                "your browser (localStorage). It cannot honestly provide: "
                + ", ".join(unsupported)
                + ". Those need a server, accounts, or a payment provider. "
                "Remove that requirement and the local version can be built."
            ),
        }

    stripped = re.sub(r"^(please\s+)?(make|build|create|generate)\s+(me\s+)?",
                      "", text.lower()).strip(" .!?")
    # A short prompt is only vague if it names nothing trackable:
    # "Notes journal with sort" is short but perfectly specific.
    has_specific = any(kw in low for name, tpl in TEMPLATES.items()
                       if name != "tracker" for kw in tpl["keywords"])
    if stripped in VAGUE or (len(text.split()) <= 4 and not has_specific):
        return {
            "status": "needs_clarification",
            "prompt": text,
            "questions": [
                "What should the app track? (expenses, habits, inventory, "
                "notes, tasks, books, workouts...)",
                "Which fields should each record have?",
                "Do you need search, filter, sort, stats, or CSV export?",
            ],
        }

    # Template: longest specific keyword match wins, so "job application
    # tracker" beats "tracker". The generic tracker template is only a
    # fallback: its keywords ("tracker", "track", "log") appear inside
    # almost every specific prompt and must not outvote them.
    best, best_len = "tracker", 0
    for name, tpl in TEMPLATES.items():
        if name == "tracker":
            continue
        for kw in tpl["keywords"]:
            if kw in low and len(kw) > best_len:
                best, best_len = name, len(kw)
    tpl = TEMPLATES[best]

    features = list(tpl["features"])
    for feature, keys in FEATURE_KEYWORDS.items():
        if any(k in low for k in keys) and feature not in features:
            features.append(feature)
    # Explicit opt-outs: "no export", "without stats".
    for feature in list(features):
        if feature == "crud":
            continue
        if re.search(r"\b(no|without|remove)\s+" + feature.replace("_", " "),
                     low):
            features.remove(feature)

    theme_name = next((t for t in THEMES
                       if re.search(rf"\b{t}\b", low)), "blue")
    if "dark_mode" in features and theme_name == "blue":
        theme_name = "dark"

    title = tpl["title"]
    m = (re.search(r'called\s+"([^"]+)"', text, re.I)
         or re.search(r"called\s+([A-Z][\w ]{1,40}?)(?:\.|,|$)", text)
         or re.search(r'"([^"]{2,60})"', text))
    if m:
        title = m.group(1).strip()

    fields = _custom_fields(text) or [dict(f) for f in tpl["fields"]]

    return {
        "status": "ok",
        "prompt": text,
        "title": title,
        "template": best,
        "entity": tpl["entity"],
        "entity_plural": tpl["plural"],
        "fields": fields,
        "features": features,
        "theme": theme_name,
        "storage_key": "zero-code-" + _slug(title),
    }


# --------------------------------------------------------------------------
# HTML generation. User data is rendered with textContent only; the
# generated JavaScript contains no innerHTML at all.
# --------------------------------------------------------------------------

_CSS = """
:root{--primary:__PRIMARY__;--accent:__ACCENT__;--bg:__BG__;--ink:#17202b;
--card:#ffffff;--line:#d7dee8}
body.dark{--bg:#0f172a;--card:#1e293b;--ink:#e2e8f0;--line:#334155;
--accent:#1e293b}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
background:var(--bg);color:var(--ink)}
header{background:var(--primary);color:#fff;padding:1.2rem}
header h1{margin:0;font-size:1.5rem}
header p{margin:.3rem 0 0;opacity:.9}
main{max-width:960px;margin:0 auto;padding:1rem;display:grid;gap:1rem}
section{background:var(--card);border:1px solid var(--line);
border-radius:12px;padding:1rem}
label{display:block;font-weight:600;margin:.6rem 0 .25rem}
input,select,textarea{width:100%;padding:.55rem;border:1px solid var(--line);
border-radius:8px;background:var(--card);color:var(--ink);font:inherit}
button{background:var(--primary);color:#fff;border:0;border-radius:8px;
padding:.55rem 1rem;font:inherit;cursor:pointer;margin:.4rem .4rem 0 0}
button.secondary{background:var(--accent);color:var(--ink)}
button.danger{background:#b91c1c}
.toolbar{display:flex;flex-wrap:wrap;gap:.6rem;align-items:end}
.toolbar>div{flex:1 1 180px}
table{width:100%;border-collapse:collapse;margin-top:.8rem}
th,td{text-align:left;padding:.5rem;border-bottom:1px solid var(--line);
vertical-align:top;overflow-wrap:anywhere}
th{background:var(--accent)}
.stats{display:flex;flex-wrap:wrap;gap:.8rem}
.stat{background:var(--accent);border-radius:10px;padding:.7rem 1rem;
min-width:130px}
.stat b{display:block;font-size:1.3rem}
.error{color:#b91c1c;min-height:1.2em}
:focus-visible{outline:3px solid var(--primary);outline-offset:2px}
@media(max-width:640px){table{font-size:.9rem}th,td{padding:.35rem}}
"""

_JS = r"""
"use strict";
const SCHEMA = __SCHEMA_JSON__;
const KEY = SCHEMA.storage_key;
let records = load();
let editingId = null;

function load() {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return JSON.parse(raw);
  } catch (e) { /* corrupted storage falls through to seed */ }
  return seed();
}
function save() { localStorage.setItem(KEY, JSON.stringify(records)); }
function seed() {
  const row = {};
  SCHEMA.fields.forEach(function (f, i) {
    if (f.type === "number") row[f.name] = (i + 1) * 10;
    else if (f.type === "date") row[f.name] = "2026-12-26";
    else if (f.type === "checkbox") row[f.name] = false;
    else if (f.type === "select") row[f.name] = f.options[0];
    else if (f.type === "email") row[f.name] = "sample@example.com";
    else row[f.name] = "Sample " + f.label.toLowerCase();
  });
  row.id = "seed-1";
  return [row];
}
function el(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}
function displayValue(field, value) {
  if (field.type === "checkbox") return value ? "Yes" : "No";
  if (value === undefined || value === null || value === "") return "-";
  return String(value);
}
function visibleRecords() {
  let rows = records.slice();
  const search = document.getElementById("search");
  if (search && search.value) {
    const q = search.value.toLowerCase();
    rows = rows.filter(function (r) {
      return SCHEMA.fields.some(function (f) {
        return displayValue(f, r[f.name]).toLowerCase().includes(q);
      });
    });
  }
  const filter = document.getElementById("filter");
  if (filter && filter.value) {
    rows = rows.filter(function (r) {
      return String(r[filter.dataset.field]) === filter.value;
    });
  }
  const sort = document.getElementById("sort");
  if (sort && sort.value) {
    const field = SCHEMA.fields.find(function (f) {
      return f.name === sort.value;
    });
    rows.sort(function (a, b) {
      const av = a[sort.value], bv = b[sort.value];
      if (field && field.type === "number") return (av || 0) - (bv || 0);
      return String(av || "").localeCompare(String(bv || ""));
    });
  }
  return rows;
}
function renderStats() {
  const box = document.getElementById("stats");
  if (!box) return;
  box.replaceChildren();
  const count = el("div"); count.className = "stat";
  count.append(el("b", String(records.length)),
               el("span", "Total " + SCHEMA.entity_plural));
  box.append(count);
  SCHEMA.fields.filter(function (f) { return f.type === "number"; })
    .forEach(function (f) {
      const total = records.reduce(function (sum, r) {
        return sum + (Number(r[f.name]) || 0);
      }, 0);
      const card = el("div"); card.className = "stat";
      card.append(el("b", String(Math.round(total * 100) / 100)),
                  el("span", "Total " + f.label.toLowerCase()));
      box.append(card);
    });
}
function render() {
  renderStats();
  const tbody = document.getElementById("rows");
  tbody.replaceChildren();
  const rows = visibleRecords();
  document.getElementById("empty").hidden = rows.length > 0;
  rows.forEach(function (record) {
    const tr = el("tr");
    SCHEMA.fields.forEach(function (f) {
      tr.append(el("td", displayValue(f, record[f.name])));
    });
    const actions = el("td");
    const edit = el("button", "Edit");
    edit.className = "secondary";
    edit.setAttribute("aria-label", "Edit record");
    edit.addEventListener("click", function () { startEdit(record); });
    const del = el("button", "Delete");
    del.className = "danger";
    del.setAttribute("aria-label", "Delete record");
    del.addEventListener("click", function () {
      records = records.filter(function (r) { return r.id !== record.id; });
      save(); render(); announce("Record deleted.");
    });
    actions.append(edit, del);
    tr.append(actions);
    tbody.append(tr);
  });
}
function announce(message) {
  document.getElementById("status").textContent = message;
}
function startEdit(record) {
  editingId = record.id;
  SCHEMA.fields.forEach(function (f) {
    const input = document.getElementById("field-" + f.name);
    if (f.type === "checkbox") input.checked = Boolean(record[f.name]);
    else input.value = record[f.name] === undefined ? "" : record[f.name];
  });
  document.getElementById("submit").textContent = "Save changes";
  document.getElementById("cancel-edit").hidden = false;
  announce("Editing record. Change the fields and save.");
}
function resetForm() {
  editingId = null;
  document.getElementById("record-form").reset();
  document.getElementById("submit").textContent =
    "Add " + SCHEMA.entity;
  document.getElementById("cancel-edit").hidden = true;
}
function readForm() {
  const record = {};
  const errors = [];
  SCHEMA.fields.forEach(function (f) {
    const input = document.getElementById("field-" + f.name);
    let value = f.type === "checkbox" ? input.checked : input.value.trim();
    if (f.required && (value === "" || value === undefined)) {
      errors.push(f.label + " is required.");
    }
    if (f.type === "number" && value !== "") {
      value = Number(value);
      if (Number.isNaN(value)) errors.push(f.label + " must be a number.");
      if (value < 0) errors.push(f.label + " cannot be negative.");
    }
    if (f.type === "email" && value &&
        !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(value)) {
      errors.push(f.label + " must be a valid email address.");
    }
    record[f.name] = value;
  });
  return { record: record, errors: errors };
}
document.getElementById("record-form")
  .addEventListener("submit", function (event) {
    event.preventDefault();
    const result = readForm();
    const errorBox = document.getElementById("form-error");
    if (result.errors.length) {
      errorBox.textContent = result.errors.join(" ");
      return;
    }
    errorBox.textContent = "";
    if (editingId) {
      result.record.id = editingId;
      records = records.map(function (r) {
        return r.id === editingId ? result.record : r;
      });
      announce("Record updated.");
    } else {
      result.record.id = "r" + Date.now() + "-" +
        Math.floor(Math.random() * 100000);
      records.push(result.record);
      announce("Record added.");
    }
    save(); resetForm(); render();
  });
document.getElementById("cancel-edit")
  .addEventListener("click", function () {
    resetForm(); announce("Edit cancelled.");
  });
["search", "filter", "sort"].forEach(function (id) {
  const node = document.getElementById(id);
  if (node) node.addEventListener("input", render);
});
const exportBtn = document.getElementById("export");
if (exportBtn) exportBtn.addEventListener("click", function () {
  const esc = function (v) {
    return '"' + String(v === undefined ? "" : v).replace(/"/g, '""') + '"';
  };
  const lines = [SCHEMA.fields.map(function (f) {
    return esc(f.label);
  }).join(",")];
  records.forEach(function (r) {
    lines.push(SCHEMA.fields.map(function (f) {
      return esc(displayValue(f, r[f.name]));
    }).join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = SCHEMA.storage_key + ".csv";
  link.click();
  URL.revokeObjectURL(link.href);
  announce("CSV exported.");
});
const themeBtn = document.getElementById("theme-toggle");
if (themeBtn) themeBtn.addEventListener("click", function () {
  document.body.classList.toggle("dark");
});
if (SCHEMA.theme === "dark") document.body.classList.add("dark");
render();
"""


def _field_input(field):
    fid = "field-" + field["name"]
    label = html.escape(field["label"])
    req = " required" if field["required"] else ""
    star = " *" if field["required"] else ""
    if field["type"] == "select":
        options = "".join(
            f'<option value="{html.escape(o, quote=True)}">'
            f"{html.escape(o)}</option>" for o in field["options"])
        control = f'<select id="{fid}" name="{field["name"]}"{req}>{options}</select>'
    elif field["type"] == "textarea":
        control = (f'<textarea id="{fid}" name="{field["name"]}" rows="3"'
                   f"{req}></textarea>")
    elif field["type"] == "checkbox":
        control = (f'<input id="{fid}" name="{field["name"]}" '
                   f'type="checkbox">')
    else:
        step = ' step="any" min="0"' if field["type"] == "number" else ""
        control = (f'<input id="{fid}" name="{field["name"]}" '
                   f'type="{field["type"]}"{step}{req}>')
    return f'<label for="{fid}">{label}{star}</label>{control}'


def generate_html(schema):
    """Render one self-contained HTML app from an ok schema."""
    if schema.get("status") != "ok":
        raise ValueError("Cannot generate an app from a schema with "
                         f"status {schema.get('status')!r}: "
                         + schema.get("message", "clarification needed"))
    theme = THEMES[schema["theme"]]
    features = schema["features"]
    title = html.escape(schema["title"])
    entity = html.escape(schema["entity"])
    plural = html.escape(schema["entity_plural"])

    toolbar = []
    if "search" in features:
        toolbar.append(
            '<div data-feature="search"><label for="search">Search</label>'
            '<input id="search" type="search" '
            f'placeholder="Search {plural}"></div>')
    filter_field = next((f for f in schema["fields"]
                         if f["type"] == "select"), None)
    if "filter" in features and filter_field:
        options = '<option value="">All</option>' + "".join(
            f'<option value="{html.escape(o, quote=True)}">'
            f"{html.escape(o)}</option>" for o in filter_field["options"])
        toolbar.append(
            f'<div data-feature="filter"><label for="filter">Filter by '
            f'{html.escape(filter_field["label"].lower())}</label>'
            f'<select id="filter" data-field="{filter_field["name"]}">'
            f"{options}</select></div>")
    if "sort" in features:
        options = '<option value="">Default order</option>' + "".join(
            f'<option value="{f["name"]}">{html.escape(f["label"])}</option>'
            for f in schema["fields"])
        toolbar.append(
            '<div data-feature="sort"><label for="sort">Sort by</label>'
            f'<select id="sort">{options}</select></div>')
    if "export" in features:
        toolbar.append(
            '<div data-feature="export"><button id="export" '
            'type="button" class="secondary">Export CSV</button></div>')
    if "dark_mode" in features:
        toolbar.append(
            '<div data-feature="dark_mode"><button id="theme-toggle" '
            'type="button" class="secondary">Toggle dark mode</button></div>')

    stats = ('<section data-feature="stats" aria-label="Statistics">'
             '<h2>Summary</h2><div class="stats" id="stats"></div></section>'
             if "stats" in features else "")
    headers = "".join(f'<th scope="col">{html.escape(f["label"])}</th>'
                      for f in schema["fields"])
    form_fields = "\n".join(_field_input(f) for f in schema["fields"])
    css = (_CSS.replace("__PRIMARY__", theme["primary"])
               .replace("__ACCENT__", theme["accent"])
               .replace("__BG__", theme["bg"]))
    schema_json = (json.dumps(schema)
                   .replace("<", "\\u003c").replace(">", "\\u003e")
                   .replace("&", "\\u0026"))
    js = _JS.replace("__SCHEMA_JSON__", schema_json)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<header>
<h1>{title}</h1>
<p>Your {plural}, stored only in this browser.</p>
</header>
<main>
{stats}
<section aria-label="Add or edit">
<h2>Add {entity}</h2>
<form id="record-form" novalidate>
{form_fields}
<p class="error" id="form-error" role="alert"></p>
<button id="submit" type="submit">Add {entity}</button>
<button id="cancel-edit" type="button" class="secondary" hidden>Cancel edit</button>
</form>
</section>
<section aria-label="Records">
<h2>Your {plural}</h2>
<div class="toolbar">
{chr(10).join(toolbar)}
</div>
<p id="status" aria-live="polite"></p>
<p id="empty" hidden>No records match yet.</p>
<table>
<thead><tr>{headers}<th scope="col">Actions</th></tr></thead>
<tbody id="rows"></tbody>
</table>
</section>
</main>
<script>{js}</script>
</body>
</html>
"""


def build_app(prompt):
    """Parse + generate. Returns (schema, html_or_None)."""
    schema = parse_prompt(prompt)
    if schema["status"] != "ok":
        return schema, None
    return schema, generate_html(schema)


# --------------------------------------------------------------------------
# Evaluation: labelled prompts + generated-HTML checks.
# --------------------------------------------------------------------------

LABELLED = [
    # prompt, template, expected extra features, theme
    ("Build an expense tracker with search and export to CSV", "expense",
     {"search", "export"}, "blue"),
    ("I need a purple habit tracker with stats", "habit", {"stats"}, "purple"),
    ("Create an inventory app for my shop stock with filter and sort",
     "inventory", {"filter", "sort"}, "blue"),
    ("Make a notes app with search", "notes", {"search"}, "blue"),
    ("Build a task tracker with a dashboard", "task", {"stats"}, "blue"),
    ("Workout log app with export", "workout", {"export"}, "blue"),
    ("A reading list for my books, green theme", "book", set(), "green"),
    ("Contact book with search and CSV download", "contact",
     {"search", "export"}, "blue"),
    ("Recipe box with filter by difficulty", "recipe", {"filter"}, "blue"),
    ("Job application tracker with stats and export", "job",
     {"stats", "export"}, "blue"),
    ("Plant care tracker for my garden watering", "plant", set(), "blue"),
    ("Subscription tracker showing totals", "subscription",
     {"stats"}, "blue"),
    ("Expense tracker, orange, with dark mode", "expense",
     {"dark_mode"}, "orange"),
    ("Habit tracker with search and sort", "habit",
     {"search", "sort"}, "blue"),
    ("Inventory manager, teal theme, no export", "inventory", set(), "teal"),
    ("Notes journal with sort", "notes", {"sort"}, "blue"),
    ("Todo checklist app with filter by status", "task", {"filter"}, "blue"),
    ("Gym exercise log with statistics", "workout", {"stats"}, "blue"),
    ("Library app to track novels I read", "book", set(), "blue"),
    ("Meal planner for recipes with search", "recipe", {"search"}, "blue"),
]
UNSUPPORTED_PROMPTS = [
    "Build an expense tracker with user login and accounts",
    "Make a shop app that accepts payment by card",
    "Inventory app with cloud sync across devices",
    "Task app shared with my team in real-time",
    "Publish online my notes app with a custom domain",
]
VAGUE_PROMPTS = ["Make an app", "Build something cool", "I need a website"]
# Harder probes, not tuned against: mixed intent and unseen domains.
HARD_PROMPTS = [
    ("Book club budget tracker for our monthly spending", "expense"),
    ("Track my water intake every day", "habit"),
    ("App for clinic patient appointments and visits", "tracker"),
    ("Log my fishing trips with locations and catches", "tracker"),
    ("Manage my rental properties and tenants", "tracker"),
    ("Keep a list of wines I have tasted with ratings", "tracker"),
]

SAMPLE_PROMPTS = [
    ("expense-tracker.html",
     "Build a purple expense tracker with search, filter, stats and "
     "export to CSV"),
    ("habit-tracker.html",
     "Create a green habit tracker with stats and dark mode"),
    ("inventory-manager.html",
     "Inventory manager for shop stock with search, sort and export"),
]


def validate_html(page, schema):
    checks = {
        "doctype": page.startswith("<!DOCTYPE html>"),
        "title_escaped": f"<title>{html.escape(schema['title'])}</title>" in page,
        "no_external_resources": not re.search(
            r'(src|href)\s*=\s*"https?://', page),
        "no_innerhtml": "innerHTML" not in page,
        "uses_textcontent": "textContent" in page,
        "local_storage": "localStorage" in page,
        "labels_for_all_fields": all(
            f'<label for="field-{f["name"]}">' in page
            for f in schema["fields"]),
        "aria_live_status": 'aria-live="polite"' in page,
        "features_present": all(
            f'data-feature="{feat}"' in page
            for feat in schema["features"] if feat != "crud"),
        "crud_present": all(s in page for s in
                            ("record-form", "Delete", "Edit")),
    }
    return checks


def evaluate():
    template_hits = theme_hits = 0
    tp = fp = fn = 0
    rows = []
    for prompt, template, expected, theme in LABELLED:
        schema = parse_prompt(prompt)
        ok_template = schema.get("template") == template
        ok_theme = schema.get("theme") == theme
        template_hits += ok_template
        theme_hits += ok_theme
        got = set(schema.get("features", [])) - {"crud"}
        # Expected = template defaults union labelled extras; the label
        # only asserts extras, so score extras precision/recall on those.
        tp += len(expected & got)
        fp += len(got - expected - set(TEMPLATES[template]["features"]))
        fn += len(expected - got)
        rows.append({"prompt": prompt, "template": schema.get("template"),
                     "expected_template": template,
                     "features": sorted(got), "theme": schema.get("theme")})
    unsupported_hits = sum(
        parse_prompt(p)["status"] == "unsupported"
        for p in UNSUPPORTED_PROMPTS)
    vague_hits = sum(
        parse_prompt(p)["status"] == "needs_clarification"
        for p in VAGUE_PROMPTS)

    # Security probe: hostile title must be escaped everywhere.
    evil = parse_prompt(
        'Build an expense tracker called "<script>alert(1)</script>"')
    evil_html = generate_html(evil)
    security = {
        "script_title_escaped": "<script>alert(1)</script>" not in evil_html,
        "no_innerhtml_in_generated_js": "innerHTML" not in evil_html,
        "schema_json_escaped": "\\u003cscript\\u003e" in evil_html,
    }

    samples, html_checks = {}, {}
    for filename, prompt in SAMPLE_PROMPTS:
        schema, page = build_app(prompt)
        samples[filename] = page
        html_checks[filename] = validate_html(page, schema)

    hard_rows = [{"prompt": p, "expected": t,
                  "got": parse_prompt(p).get("template")}
                 for p, t in HARD_PROMPTS]
    hard_hits = sum(r["got"] == r["expected"] for r in hard_rows)

    n = len(LABELLED)
    metrics = {
        "hard_probe_accuracy": round(hard_hits / len(HARD_PROMPTS), 4),
        "hard_probes": hard_rows,
        "labelled_prompts": n,
        "template_accuracy": round(template_hits / n, 4),
        "theme_accuracy": round(theme_hits / n, 4),
        "feature_extra_precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
        "feature_extra_recall": round(tp / (tp + fn), 4) if tp + fn else 1.0,
        "unsupported_refusal": f"{unsupported_hits}/{len(UNSUPPORTED_PROMPTS)}",
        "vague_clarification": f"{vague_hits}/{len(VAGUE_PROMPTS)}",
        "security_checks": security,
        "sample_html_checks": html_checks,
        "sample_html_all_pass": all(
            all(c.values()) for c in html_checks.values()),
        "failures": [
            "Keyword routing: 'library app to track novels' relies on "
            "template keywords; a prompt about a 'book club budget' would "
            "route to expense or book depending on keyword length, not "
            "intent.",
            "Custom-field parsing only understands 'with fields a, b, c' "
            "lists; fields described in prose are ignored and template "
            "defaults are used instead.",
            "Generated apps are single-user and single-browser: clearing "
            "site data deletes records, and there is no backup except "
            "manual CSV export.",
            "No charts: 'stats' is totals and counts, not graphs, despite "
            "the word dashboard in prompts.",
        ],
    }
    examples = {
        "labelled_rows": rows,
        "unsupported_example": parse_prompt(UNSUPPORTED_PROMPTS[0]),
        "vague_example": parse_prompt(VAGUE_PROMPTS[0]),
        "sample_schemas": {name: parse_prompt(prompt)
                           for name, prompt in SAMPLE_PROMPTS},
    }
    return metrics, examples, samples


def main():
    here = Path(__file__).resolve().parent.parent
    metrics, examples, samples = evaluate()
    out = here / "outputs"
    (out / "sample-apps").mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    for filename, page in samples.items():
        (out / "sample-apps" / filename).write_text(page)
    print("Project 7 - Zero-Code App Builder")
    print(f"Template accuracy : {metrics['template_accuracy']:.4f} "
          f"({metrics['labelled_prompts']} labelled prompts)")
    print(f"Theme accuracy    : {metrics['theme_accuracy']:.4f}")
    print(f"Feature extras    : precision "
          f"{metrics['feature_extra_precision']:.4f}, recall "
          f"{metrics['feature_extra_recall']:.4f}")
    print(f"Unsupported       : {metrics['unsupported_refusal']} refused")
    print(f"Vague             : {metrics['vague_clarification']} clarified")
    print(f"Sample HTML checks: "
          f"{'all pass' if metrics['sample_html_all_pass'] else 'FAIL'}")
    print("Sample apps written to outputs/sample-apps/")


if __name__ == "__main__":
    main()
