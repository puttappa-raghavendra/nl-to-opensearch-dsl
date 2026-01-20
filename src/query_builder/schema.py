"""Schema configuration for OpenSearch field mappings."""

from pathlib import Path
from typing import Optional

import yaml


class SchemaConfig:
    """
    Manages OpenSearch schema configuration.
    
    Maps resource types to indices and field names.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize schema configuration.

        Args:
            config_path: Path to schema.yaml configuration file
        """
        self.config = self._load_config(config_path)
        self._build_lookups()

    def _load_config(self, config_path: Optional[str]) -> dict:
        """Load configuration from YAML file."""
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        
        # Default configuration
        return {
            "resource_types": {
                "vm": {
                    "index": "vms-*",
                    "aliases": ["vm", "vms", "virtual machine", "virtual machines"],
                    "fields": {
                        "status": "vm.status",
                        "tags": "vm.tags",
                        "name": "vm.name",
                        "id": "vm.id",
                        "cpu": "vm.cpu",
                        "memory": "vm.memory",
                        "disk": "vm.disk",
                        "created": "@timestamp",
                    },
                },
                "deployment": {
                    "index": "deployments-*",
                    "aliases": ["deployment", "deployments", "cloudify"],
                    "fields": {
                        "status": "deployment.status",
                        "tags": "deployment.tags",
                        "name": "deployment.name",
                        "id": "deployment.id",
                        "created": "@timestamp",
                    },
                },
            },
            "status_mappings": {
                "running": ["running", "active", "up"],
                "failed": ["failed", "error", "crashed"],
                "stopped": ["stopped", "terminated", "down"],
            },
        }

    def _build_lookups(self):
        """Build lookup dictionaries for fast access."""
        # Alias to resource type mapping
        self.alias_to_type = {}
        for rtype, data in self.config.get("resource_types", {}).items():
            for alias in data.get("aliases", []):
                self.alias_to_type[alias.lower()] = rtype
        
        # Status normalization
        self.status_mapping = {}
        for status, aliases in self.config.get("status_mappings", {}).items():
            for alias in aliases:
                self.status_mapping[alias.lower()] = status

    def get_resource_type(self, alias: str) -> Optional[str]:
        """Get canonical resource type from alias."""
        return self.alias_to_type.get(alias.lower())

    def get_index(self, resource_type: str) -> Optional[str]:
        """Get OpenSearch index pattern for resource type."""
        rtype_config = self.config.get("resource_types", {}).get(resource_type)
        if rtype_config:
            return rtype_config.get("index")
        return None

    def get_indices(self, resource_types: list[str]) -> list[str]:
        """Get indices for multiple resource types."""
        indices = []
        for rtype in resource_types:
            idx = self.get_index(rtype)
            if idx and idx not in indices:
                indices.append(idx)
        return indices

    def get_field(self, resource_type: str, field_name: str) -> Optional[str]:
        """
        Get OpenSearch field path for a resource type and field.

        Args:
            resource_type: Canonical resource type (e.g., "vm")
            field_name: Field name (e.g., "status")

        Returns:
            Full field path (e.g., "vm.status")
        """
        rtype_config = self.config.get("resource_types", {}).get(resource_type)
        if rtype_config:
            fields = rtype_config.get("fields", {})
            return fields.get(field_name)
        return None

    def get_common_field(self, field_name: str, resource_types: list[str]) -> str:
        """
        Get common field name when querying multiple resource types.
        
        Falls back to just the field name if resources have different paths.
        """
        if len(resource_types) == 1:
            return self.get_field(resource_types[0], field_name) or field_name
        
        # For multiple resource types, use the base field name
        # This assumes a common schema or field aliasing in OpenSearch
        return field_name

    def normalize_status(self, status: str) -> str:
        """Normalize status value to canonical form."""
        return self.status_mapping.get(status.lower(), status)

    def get_timestamp_field(self) -> str:
        """Get the timestamp field name."""
        return "@timestamp"

    def get_all_resource_types(self) -> list[str]:
        """Get list of all configured resource types."""
        return list(self.config.get("resource_types", {}).keys())

    def get_resource_config(self, resource_type: str) -> Optional[dict]:
        """Get full configuration for a resource type."""
        return self.config.get("resource_types", {}).get(resource_type)
