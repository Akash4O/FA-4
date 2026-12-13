from __future__ import annotations

from pathlib import Path

import yaml


def system_prompt(agent_name: str) -> str:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "persona_clinical_agent.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    agent = config.get("agents", {}).get(agent_name) or config.get("rag_agents", {}).get(agent_name)
    if not agent:
        raise KeyError(f"Persona '{agent_name}' is not defined in {config_path}")
    return f"{agent['persona']}: {agent['responsibility']} {agent['system_prompt']}"
