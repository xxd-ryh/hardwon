"""hardwon - lessons, not lore.

An experience-distillation runtime for agents. Captures execution traces,
distills them into structured lessons, and re-injects them on future tasks -
with pollution defense as a first-class citizen: lessons are DATA, never
instructions, and the pipeline is designed so that prompt injection cannot
persist through the experience library.
"""

__version__ = "0.1.0"
