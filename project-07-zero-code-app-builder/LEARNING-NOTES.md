# Learning Notes — Project 7 Zero-Code App Builder

## The schema is the product

The useful intermediate representation is not HTML, it is the app
schema: entity, fields with types, features, theme. The prompt parser
produces a schema; the generator consumes one. That split is what
makes the system testable (score the schema against labels), safe
(validate before rendering), and extensible (a future LLM could emit
schemas while the renderer and its guarantees stay unchanged).
Generating raw code directly from a prompt throws all three away.

## Fallbacks must not compete

The first routing bug is a general lesson: a generic fallback scored
in the same pool as specific options will win whenever its surface
form is common ("tracker" appears in "habit tracker"). Fallbacks
should be tried last, not scored alongside. The same shape appears
in intent routing (Project 5) and retrieval (Project 3): a
catch-all with a strong surface signal silently eats specific cases.

## Refusal is a feature with a test

"Build me an app with login" from a localStorage generator can only
produce a dishonest artifact. Refusing — with the reason and the
buildable alternative — is the correct output, and it belongs in the
evaluation set (5/5) next to the successes. Project 3 refused
questions the document could not answer; this project refuses apps
the runtime cannot honestly provide. Same discipline, different layer.

## Generated code needs artifact tests

Unit-testing the generator's functions does not prove the generated
app works. The checks that matter run on the output file: labels
exist for every field, requested features are present, no external
resources, no `innerHTML`, JavaScript parses. The hostile-title probe
is the security version of the same idea: feed the generator an
attack and inspect the artifact.

## textContent-only is a design decision, not a style

Removing `innerHTML` entirely costs a little verbosity and buys a
guarantee that is trivially auditable: user data cannot become
markup, anywhere, including future edits that follow the same rule.
Escaping at each insertion point is the alternative, and it fails
the first time someone forgets one.

## Ceilings again

20/20 on the labelled prompts after fixing three routing bugs
against that same set. The number that means something is the
harder probe set (5/6), and the failure there is instructive:
"track my water intake" is a habit app to a human and a generic
tracker to keyword matching. That gap — intent vs keywords — is
precisely where a language model would earn its place in the parser,
and precisely what this project does not claim to have.
