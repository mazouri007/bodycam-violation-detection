import datetime
import importlib
from typing import Iterable

from mmengine import DefaultScope


def _import_existing_modules(module_names: Iterable[str]) -> None:
    """Import bundled MMACTION modules that actually exist in this repo.

    The local mmaction2 copy in this project is trimmed down and does not ship
    every upstream package (for example ``mmaction.datasets``). Importing only
    the modules that exist is enough for our training path, which only builds
    model components from the registry.
    """
    for module_name in module_names:
        if importlib.util.find_spec(module_name) is not None:
            importlib.import_module(module_name)


def prepare_mmaction_registry(init_default_scope: bool = True) -> None:
    """Register the available MMACTION modules without assuming full upstream layout."""
    _import_existing_modules((
        'mmaction.models',
        'mmaction.engine',
        'mmaction.evaluation',
        'mmaction.structures',
        'mmaction.visualization',
    ))

    if not init_default_scope:
        return

    never_created = (DefaultScope.get_current_instance() is None or
                     not DefaultScope.check_instance_created('mmaction'))
    if never_created:
        DefaultScope.get_instance('mmaction', scope_name='mmaction')
        return

    current_scope = DefaultScope.get_current_instance()
    if current_scope.scope_name != 'mmaction':
        DefaultScope.get_instance(
            f'mmaction-{datetime.datetime.now()}',
            scope_name='mmaction')
