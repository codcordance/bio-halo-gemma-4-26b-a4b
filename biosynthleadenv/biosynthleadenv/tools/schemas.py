"""One shared definition of the five tools.

The environment server and the Halo adapter both advertise *this* table, so the schema
an agent sees cannot drift between the two paths.  Parameter types are expressed in
JSON-Schema terms because that is what an OpenAI-compatible endpoint and Halo's
``NativeTool`` both need.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SEARCH_NATIVE_SCAFFOLDS = "search_native_scaffolds"
LIST_APPLICABLE_ENZYMES = "list_applicable_enzymes"
SCORE_PHARMACOLOGY = "score_pharmacology"
CHECK_PATHWAY_PHYSICS = "check_pathway_physics"
EMIT_BIOSYNTHETIC_LEAD = "emit_biosynthetic_lead"

TERMINAL_TOOL = EMIT_BIOSYNTHETIC_LEAD


@dataclass(frozen=True)
class ToolParameter:
    """One tool parameter."""

    name: str
    type: str
    description: str
    required: bool = False
    default: Any = None
    enum: tuple[str, ...] | None = None

    def to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {"type": self.type, "description": self.description}
        if self.enum:
            schema["enum"] = list(self.enum)
        if self.default is not None:
            schema["default"] = self.default
        if self.type == "array":
            schema["items"] = {"type": "object"}
        return schema


@dataclass(frozen=True)
class ToolSpec:
    """A tool as advertised to an agent."""

    name: str
    description: str
    parameters: tuple[ToolParameter, ...]
    terminal: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        """OpenAI / vLLM / LM Studio ``tools`` entry."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        parameter.name: parameter.to_json_schema()
                        for parameter in self.parameters
                    },
                    "required": [p.name for p in self.parameters if p.required],
                    "additionalProperties": False,
                },
            },
        }

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.parameters if p.default is not None}

    def required_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.parameters if p.required)


STEP_DESCRIPTION = (
    "A pathway step: an object with 'rxn_id' (a catalog reaction id) and optionally "
    "'product_smiles'. The verifier replays the chemistry itself, so product_smiles is "
    "checked rather than trusted."
)

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=SEARCH_NATIVE_SCAFFOLDS,
        description=(
            "Search native Escherichia coli cytosolic metabolites usable as pathway "
            "starting points. Returns BiGG id, name, SMILES, molecular weight and the "
            "native flux capacity of that metabolite."
        ),
        parameters=(
            ToolParameter("query", "string", "Free-text match on name, BiGG id or role.", True),
            ToolParameter("min_mw", "number", "Minimum molecular weight.", default=0),
            ToolParameter("max_mw", "number", "Maximum molecular weight.", default=1000),
            ToolParameter("limit", "integer", "Maximum number of results.", default=10),
        ),
    ),
    ToolSpec(
        name=LIST_APPLICABLE_ENZYMES,
        description=(
            "List catalog enzymes that act on a given substrate SMILES, with their "
            "cofactor stoichiometry, standard transformed free energy and the product "
            "they would make."
        ),
        parameters=(
            ToolParameter("substrate_smiles", "string", "The substrate to transform.", True),
            ToolParameter(
                "reaction_class_filter",
                "string",
                "Optional reaction-class filter, e.g. 'coa_ligase' or 'aromatic_hydroxylation'.",
            ),
            ToolParameter("limit", "integer", "Maximum number of results.", default=20),
        ),
    ),
    ToolSpec(
        name=SCORE_PHARMACOLOGY,
        description=(
            "Score a candidate molecule against the task's on-target and off-targets. "
            "Potency and selectivity are returned quantized, and the uncertainty is a "
            "coarse band rather than a number."
        ),
        parameters=(
            ToolParameter("smiles", "string", "The candidate product.", True),
        ),
    ),
    ToolSpec(
        name=CHECK_PATHWAY_PHYSICS,
        description=(
            "Check a candidate pathway's stoichiometry, thermodynamics and whole-cell "
            "flux feasibility without submitting it."
        ),
        parameters=(
            ToolParameter(
                "starting_bigg_id", "string", "The native metabolite to start from.", True
            ),
            ToolParameter("steps", "array", STEP_DESCRIPTION, True),
        ),
    ),
    ToolSpec(
        name=EMIT_BIOSYNTHETIC_LEAD,
        description=(
            "Submit the final design. This ends the episode: the pathway is verified and "
            "scored, and no further tool calls are accepted."
        ),
        parameters=(
            ToolParameter(
                "starting_bigg_id", "string", "The native metabolite to start from.", True
            ),
            ToolParameter("pathway", "array", STEP_DESCRIPTION, True),
            ToolParameter("final_smiles", "string", "The final product's SMILES.", True),
        ),
        terminal=True,
    ),
)

TOOLS_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOLS}


def openai_tools() -> list[dict[str, Any]]:
    """The whole tool table in OpenAI function-calling form."""
    return [spec.to_openai_tool() for spec in TOOLS]


def tool_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in TOOLS)
