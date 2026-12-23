"""PeptidePilot Agent: ReAct antimicrobial peptide design."""

__version__ = "1.0.0"


def __getattr__(name: str):
    if name == "PeptidePilotAgent":
        from .agent.loop import PeptidePilotAgent

        return PeptidePilotAgent
    raise AttributeError(name)
