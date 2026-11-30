"""Check a proposed pilot scope against already resolved source components."""

from collections import defaultdict


SIZES = ("S25", "S50", "S100")


def scope_issues(components, partitions, pilot, center_fit, subsets):
    """Report the affected IDs for a broken scope, without reading image data."""
    problems = []

    def report(rule, members=(), **context):
        problems.append({"rule": rule, "sample_ids": sorted(members), **context})

    by_component = defaultdict(set)
    for sample_id, component in components.items():
        if component:
            by_component[component].add(sample_id)

    component_roles = defaultdict(set)
    assigned = set()
    for role in ("training", "calibration", "final"):
        members = set(partitions[role])
        if len(members) != len(partitions[role]):
            report("duplicate_partition_ids", members, role=role)
        assigned.update(members)
        unknown = {member for member in members if not components.get(member)}
        if unknown:
            report("unknown_component", unknown, role=role)
        for member in members - unknown:
            component_roles[components[member]].add(role)
    if components.keys() - assigned:
        report("unassigned_ids", components.keys() - assigned)
    for component, roles in component_roles.items():
        if len(roles) > 1:
            report("source_crosses_partitions", by_component[component], roles=sorted(roles))

    training = set(partitions["training"])
    pilot_ids = set(pilot)
    fit_ids = set(center_fit)
    if not pilot_ids or len(pilot_ids) != len(pilot):
        report("invalid_pilot_list", pilot_ids)
    if not fit_ids or len(fit_ids) != len(center_fit):
        report("invalid_fit_list", fit_ids)
    if pilot_ids - training:
        report("pilot_outside_training", pilot_ids - training)
    if fit_ids - pilot_ids:
        report("fit_outside_pilot", fit_ids - pilot_ids)

    def check_whole_components(ids, scope):
        for component in {components.get(member) for member in ids} - {None, ""}:
            missing = by_component[component] - ids
            if missing:
                report("partial_source_component", missing, scope=scope)

    check_whole_components(pilot_ids, "pilot")
    for seed, sizes in subsets.items():
        low, middle, full = (list(sizes[size]) for size in SIZES)
        if list(pilot) != low[:len(pilot)]:
            report("pilot_prefix_missing", pilot_ids - set(low) or pilot_ids, seed=seed)
        if not (len(low) < len(middle) < len(full) and low == middle[:len(low)]
                and middle == full[:len(middle)]):
            low_diff = set(low) ^ set(middle[:len(low)])
            middle_diff = set(middle) ^ set(full[:len(middle)])
            report("non_nested_sizes", low_diff | middle_diff, seed=seed)
        if set(full) != training:
            report("full_size_differs_from_training", set(full) ^ training, seed=seed)
        for name, members in zip(SIZES, (low, middle, full)):
            if len(set(members)) != len(members):
                report("duplicate_size_ids", members, seed=seed, size=name)
            check_whole_components(set(members), f"{seed}/{name}")
    return problems
