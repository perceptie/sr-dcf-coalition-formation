def completed_costs(arrivals, caps, team, requirement):
    """Team-mean seconds from first arrival to last and excess supply per demanded unit."""
    last = max(arrivals)
    wait = sum(last - time for time in arrivals) / len(arrivals)
    supply = [sum(caps[i][k] for i in team) for k in range(len(requirement))]
    waste = sum(max(0, a-b) for a,b in zip(supply, requirement)) / max(1, sum(requirement))
    return float(wait), float(waste)

