import networkx as nx

def gen_dependency(act_order: list) -> dict[str, list[str]]:
    """
    Generates a mapping of activity names to their dependencies.

    Args:
        act_order (list): An ordered list of activities in the correct sequence

    Returns:
        dict[str, list[str]]: A dictionary mapping activity names to a list of their dependencies.
    """
    activity_dependencies = {}
    for en, item in enumerate(act_order):
        activity_name = item.lower()
        if en != 0:
            dependencies = [act_order[act_order.index(item) - 1]]
        else:
            dependencies = []

        if activity_name in activity_dependencies.keys(): #Check if the activity is already presnt in activity_dependencies
            activity_dependencies[activity_name].extend(dependencies) # Extend existing dependencies with new ones
        else:
            activity_dependencies[activity_name] = dependencies # Add the activity and its dependencies
    return activity_dependencies


def generate_graph_New(dependencyMapping: dict[str, list[str]],commonActs: list[str]) -> nx.DiGraph:
    """
    Generates a directed graph from the given dependency data and common activities list.

    Args:
        dependencyMapping (dict[str, list[str]]): A mapping of each activity to its dependencies.
        commonActivitites (list[str]): A list of activities considered common across flows.

    Returns:
        A directed graph that has dependency information
    """
    G = nx.DiGraph()
    # Add nodes and edges based on the dependencies
    for activity, dependencies in dependencyMapping.items():
        cond0 = 0 if len(set(dependencies).intersection(set(commonActs)))>0 else 1
        if cond0:
            for dependency in dependencies:
                G.add_edge(dependency, activity)
        elif len(dependencies) == 2:
            commonActivity = list(set(dependencies).intersection(set(commonActs)))[0]
            nonCommonDep = [dep for dep in dependencies if dep not in commonActs][0]
            G.add_edge(nonCommonDep, commonActivity)
            G.add_edge(commonActivity, activity)
    return G
