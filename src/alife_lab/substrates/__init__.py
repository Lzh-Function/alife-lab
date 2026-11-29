"""Substrate registry. Each substrate is an independent adapter."""

from __future__ import annotations

from alife_lab.substrates.agent_world.adapter import AGENT_WORLD_MANIFEST, AgentWorldAdapter
from alife_lab.substrates.base import PluginManifest, SubstrateAdapter
from alife_lab.substrates.bff.adapter import BFF_MANIFEST, BFFAdapter
from alife_lab.substrates.boids.boids import BOIDS_MANIFEST, BoidsAdapter
from alife_lab.substrates.ca.conway import CONWAY_MANIFEST, ConwayAdapter
from alife_lab.substrates.civilization_world.adapter import (
    CIVILIZATION_WORLD_MANIFEST,
    CivilizationWorldAdapter,
)
from alife_lab.substrates.connectome.adapter import CONNECTOME_MANIFEST, ConnectomeAdapter
from alife_lab.substrates.connectome.embodied_adapter import (
    FLY_EMBODIED_MANIFEST,
    FlyEmbodiedAdapter,
)
from alife_lab.substrates.connectome.fly_world_adapter import (
    FLY_WORLD_MANIFEST,
    FlyWorldAdapter,
)
from alife_lab.substrates.connectome.swarm_adapter import (
    FLY_SWARM_MANIFEST,
    FlySwarmAdapter,
)
from alife_lab.substrates.connectome.sysid_adapter import (
    CONNECTOME_SYSID_MANIFEST,
    ConnectomeSysIDAdapter,
)
from alife_lab.substrates.connectome.task_adapter import (
    CONNECTOME_TASK_MANIFEST,
    ConnectomeTaskAdapter,
)
from alife_lab.substrates.connectome.worm_adapter import (
    WORM_EMBODIED_MANIFEST,
    WormEmbodiedAdapter,
)
from alife_lab.substrates.creature.adapter import CREATURE_MANIFEST, CreatureAdapter
from alife_lab.substrates.cultural_world.adapter import (
    CULTURAL_WORLD_MANIFEST,
    CulturalWorldAdapter,
)
from alife_lab.substrates.flow_lenia.flow_lenia import FLOW_LENIA_MANIFEST, FlowLeniaAdapter
from alife_lab.substrates.gray_scott.gray_scott import GRAY_SCOTT_MANIFEST, GrayScottAdapter
from alife_lab.substrates.lenia.lenia import LENIA_MANIFEST, LeniaAdapter
from alife_lab.substrates.lenia_mc.adapter import LENIA_MC_MANIFEST, LeniaMCAdapter
from alife_lab.substrates.nca.nca_adapter import NCA_MANIFEST, NCAAdapter
from alife_lab.substrates.nca.train_adapter import NCA_TRAIN_MANIFEST, NCATrainAdapter
from alife_lab.substrates.particle_life.particle_life import (
    PARTICLE_LIFE_MANIFEST,
    ParticleLifeAdapter,
)
from alife_lab.substrates.pd_nca.adapter import PD_NCA_MANIFEST, PDNCAAdapter
from alife_lab.substrates.physarum.physarum import PHYSARUM_MANIFEST, PhysarumAdapter
from alife_lab.substrates.protocell.adapter import PROTOCELL_MANIFEST, ProtocellAdapter
from alife_lab.substrates.reaction_network.adapter import (
    REACTION_NETWORK_MANIFEST,
    ReactionNetworkAdapter,
)
from alife_lab.substrates.search.adapter import SEARCH_MANIFEST, SearchAdapter

_REGISTRY: dict[str, tuple[PluginManifest, type[SubstrateAdapter]]] = {
    "conway": (CONWAY_MANIFEST, ConwayAdapter),
    "boids": (BOIDS_MANIFEST, BoidsAdapter),
    "particle_life": (PARTICLE_LIFE_MANIFEST, ParticleLifeAdapter),
    "bff": (BFF_MANIFEST, BFFAdapter),
    "lenia": (LENIA_MANIFEST, LeniaAdapter),
    "flow_lenia": (FLOW_LENIA_MANIFEST, FlowLeniaAdapter),
    "gray_scott": (GRAY_SCOTT_MANIFEST, GrayScottAdapter),
    "physarum": (PHYSARUM_MANIFEST, PhysarumAdapter),
    "reaction_network": (REACTION_NETWORK_MANIFEST, ReactionNetworkAdapter),
    "nca_train": (NCA_TRAIN_MANIFEST, NCATrainAdapter),
    "nca": (NCA_MANIFEST, NCAAdapter),
    "pd_nca": (PD_NCA_MANIFEST, PDNCAAdapter),
    "protocell": (PROTOCELL_MANIFEST, ProtocellAdapter),
    "agent_world": (AGENT_WORLD_MANIFEST, AgentWorldAdapter),
    "lenia_mc": (LENIA_MC_MANIFEST, LeniaMCAdapter),
    "creature": (CREATURE_MANIFEST, CreatureAdapter),
    "search": (SEARCH_MANIFEST, SearchAdapter),
    "connectome": (CONNECTOME_MANIFEST, ConnectomeAdapter),
    "connectome_sysid": (CONNECTOME_SYSID_MANIFEST, ConnectomeSysIDAdapter),
    "connectome_task": (CONNECTOME_TASK_MANIFEST, ConnectomeTaskAdapter),
    "fly_embodied": (FLY_EMBODIED_MANIFEST, FlyEmbodiedAdapter),
    "fly_swarm": (FLY_SWARM_MANIFEST, FlySwarmAdapter),
    "fly_world": (FLY_WORLD_MANIFEST, FlyWorldAdapter),
    "cultural_world": (CULTURAL_WORLD_MANIFEST, CulturalWorldAdapter),
    "civilization_world": (CIVILIZATION_WORLD_MANIFEST, CivilizationWorldAdapter),
    "worm_embodied": (WORM_EMBODIED_MANIFEST, WormEmbodiedAdapter),
}


def list_substrates() -> list[PluginManifest]:
    return [manifest for manifest, _ in _REGISTRY.values()]


def get_manifest(slug: str) -> PluginManifest:
    return _REGISTRY[slug][0]


def get_adapter(slug: str) -> SubstrateAdapter:
    return _REGISTRY[slug][1]()


def has_substrate(slug: str) -> bool:
    return slug in _REGISTRY
