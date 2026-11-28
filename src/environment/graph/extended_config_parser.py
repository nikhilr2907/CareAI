import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class ItemInfo:
    item_id: str
    category: str
    unit: str
    size: str
    weight_g: float
    temperature_sensitive: bool = False
    controlled_substance: bool = False
    requires_signature: bool = False
    expiration_sensitive: bool = False


@dataclass
class InventoryCategory:
    category_name: str
    stock_level: float
    max_stock: float
    consumption_rate: float
    buffer_time: float = 2.0
    items: List[str] = field(default_factory=list)
    priority: int = 1


@dataclass
class NodeConstruction:
    equipment: List[str] = field(default_factory=list)
    num_beds: int = 0
    shelving: Dict = field(default_factory=dict)
    environmental: Dict = field(default_factory=dict)
    bedside_storage: Dict = field(default_factory=dict)


@dataclass
class ExtendedNodeConfig:
    node_id: str
    node_type: str
    name: str
    pos: tuple
    size: tuple

    construction: NodeConstruction | None = None
    inventory_categories: Dict[str, InventoryCategory] = field(default_factory=dict)
    storage_zones: Dict[str, List[str]] = field(default_factory=dict)
    patient_info: Dict = field(default_factory=dict)
    priority_items: List[str] = field(default_factory=list)


class ExtendedConfigParser:
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config_data = json.load(f)

        self.name = self.config_data.get("name", "unnamed")
        self.metadata = self.config_data.get("metadata", {})

        self.item_database: Dict[str, ItemInfo] = {}
        if "item_database" in self.config_data:
            for item_id, item_data in self.config_data["item_database"].items():
                self.item_database[item_id] = ItemInfo(item_id=item_id, **item_data)

        self.nodes: List[ExtendedNodeConfig] = []
        for node_data in self.config_data.get("nodes", []):
            self.nodes.append(self._parse_node(node_data))

        self.edges = self.config_data.get("edges", [])
        self.task_type_mappings = self.config_data.get("task_type_item_mapping", {})

    def _parse_node(self, node_data: Dict) -> ExtendedNodeConfig:
        construction = None
        if "construction" in node_data:
            const_data = node_data["construction"]
            construction = NodeConstruction(
                equipment=const_data.get("equipment", []),
                num_beds=const_data.get("num_beds", 0),
                shelving=const_data.get("shelving", {}),
                environmental=const_data.get("environmental", {}),
                bedside_storage=const_data.get("bedside_storage", {}),
            )

        inventory_categories = {}
        if "inventory" in node_data and "categories" in node_data["inventory"]:
            for cat_name, cat_data in node_data["inventory"]["categories"].items():
                inventory_categories[cat_name] = InventoryCategory(
                    category_name=cat_name,
                    stock_level=cat_data.get("stock_level", 0.0),
                    max_stock=cat_data.get("max_stock", 100.0),
                    consumption_rate=cat_data.get("consumption_rate", 0.0),
                    buffer_time=cat_data.get("buffer_time", 2.0),
                    items=cat_data.get("items", []),
                )

        storage_zones = {}
        if "inventory" in node_data and "storage_zones" in node_data["inventory"]:
            storage_zones = node_data["inventory"]["storage_zones"]

        priority_items = []
        if "inventory" in node_data:
            priority_items = node_data["inventory"].get("priority_items", [])

        return ExtendedNodeConfig(
            node_id=str(node_data["id"]),
            node_type=node_data["type"],
            name=node_data.get("name", f"Node_{node_data['id']}"),
            pos=tuple(node_data["pos"]),
            size=tuple(node_data["size"]),
            construction=construction,
            inventory_categories=inventory_categories,
            storage_zones=storage_zones,
            patient_info=node_data.get("patient_info", {}),
            priority_items=priority_items,
        )
