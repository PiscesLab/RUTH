from collections import defaultdict, deque
from ..vehicle import Vehicle


class QueuesManager:

    def __init__(self):
        self.queues = defaultdict(deque)

    def add_to_queue(self, vehicle: Vehicle):
        self.queues[(vehicle.current_node, vehicle.next_node)].append(vehicle.id)

    def remove_inactive_vehicle(self, vehicle: Vehicle):
        for queue in self.queues.values():
            if vehicle.id in queue:
                queue.remove(vehicle.id)

    def remove_vehicle(self, vehicle: Vehicle, node_from, node_to):
        # Remove this vehicle from the segment's queue. Vehicles do not
        # always leave a segment in the order they arrived at its end
        # (each vehicle is advanced on its own clock), so the leaving
        # vehicle is not necessarily at the front of the queue. The
        # previous version popped the front vehicle and asserted it was
        # the leaving one, which crashed the simulation at high vehicle
        # counts (e.g. 25,000 vehicles).
        queue = self.queues[(node_from, node_to)]
        if vehicle.id in queue:
            queue.remove(vehicle.id)
