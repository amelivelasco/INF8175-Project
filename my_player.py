"""Agent Pascal pour le jeu Quoridor.

Le joueur combine une recherche Minimax avec élagage alpha-bêta, une heuristique
de course vers l'objectif et une sélection ciblée des murs.

Auteurs : Ameli Velasco Duran (2296923) et Abdul Hamid Diop (2141605).
"""

from math import inf
from collections import deque

from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

from actions_quoridor import Orientation, Wall
from game_state_quoridor import GameStateQuoridor
from player_quoridor import PlayerQuoridor
import time

class SearchTimeout(Exception):
    """Interrompt proprement une recherche lorsque le budget du coup est épuisé."""

    pass

class MyPlayer(PlayerQuoridor):
    """Agent Quoridor de l'équipe Pascal."""

    SEARCH_DEPTH = 5
    BEAM_WIDTH = 6
    TARGETED_WALL_LIMIT = 5
    WIN_SCORE = 100_000
    WALL_MIN_ADVANTAGE = 2
    SAFE_RACE_LEAD = 2
    WALL_SELF_COST_WEIGHT = 1.5
    WALL_TURN_COST = 0.5
    WALL_RESERVE_EARLY = 3.0
    WALL_RESERVE_LATE = 0.5
    MAX_MOVE_SECONDS = 8.0
    TIME_RESERVE_SECONDS = 30.0
    TIME_FRACTION = 0.04
    MAX_TRANSPOSITION_ENTRIES = 50_000
    THREAT_DISTANCE = 2

    def __init__(self, piece_type: str, goal_row: int=0, name: str = "bob", *args, **kwargs) -> None:
        """Initialise le joueur et les caches utilisés pendant chaque coup."""
        super().__init__(piece_type, goal_row, name, *args, **kwargs)
        self._distance_cache = {}
        self._transposition_table = {}
    
    def _check_time(self):
        """Vérifie le budget de calcul et interrompt la recherche au besoin."""
        if time.monotonic() >= self._deadline:
            raise SearchTimeout()
        

    def compute_action(self, current_state: GameStateQuoridor, remaining_time: float = 15*60, **kwargs) -> Action:
        """Choisit un coup par recherche itérative dans le temps disponible.

        Les victoires et menaces immédiates sont traitées en priorité. Sinon,
        chaque profondeur terminée fournit un coup valide de repli si la
        recherche suivante dépasse son budget.
        """
        self._distance_cache.clear()
        self._transposition_table.clear()
        
        credit = max(0.0, float(remaining_time))
        my_player = next(p for p in current_state.players if p.id == self.id)
        opponent = next(p for p in current_state.players if p.id != self.id)

        my_dist = self._distance(current_state, my_player)
        opp_dist = self._distance(current_state, opponent)

        # Les fins de partie exigent davantage de temps pour éviter une erreur décisive.
        if min(my_dist, opp_dist) <= 4:
            time_fraction = 0.06
        else:
            time_fraction = 0.03

        budget = min(
            self.MAX_MOVE_SECONDS,
            credit * time_fraction,
            max(0.0, credit - self.TIME_RESERVE_SECONDS)
        )

        self._deadline = time.monotonic() + budget
        
        moves = current_state._legal_moves()
        if not moves:
            raise RuntimeError("No legal pawn move available.")

        best_action = moves[0]

        try:
            self._check_time()
            actions = self._candidate_actions(current_state)

            tactical_move = self._tactical_action(current_state, actions)
            if tactical_move is not None:
                return tactical_move

            self._check_time()
            
            simple_move = self._get_fast_forward_move(current_state)
            if simple_move is not None:
                return simple_move
            
            max_depth, self._beam_width = self._search_settings(current_state, credit)
            max_depth = min(max_depth, self.SEARCH_DEPTH)

            candidates = self._ordered_successors(current_state, actions, True)
            if not candidates:
                return best_action

            best_action = candidates[0][0]
            
            for depth in range(1, max_depth + 1):
                iteration_best = best_action
                iteration_value = -inf
                alpha, beta = -inf, inf
            

                for action, child in candidates:
                    self._check_time()
                    value = self._minimax(child, depth - 1, alpha, beta)
                    if value > iteration_value:
                        iteration_value = value
                        iteration_best = action
                    alpha = max(alpha, iteration_value)
                    
                best_action = iteration_best
                
        except SearchTimeout:
            pass
        

        return best_action
    
    
    def _lookup_transposition(self, key, alpha: float, beta: float):
        """Réutilise une évaluation mémorisée et resserre la fenêtre alpha-bêta."""
        cached = self._transposition_table.get(key)
        if cached is None:
            return None, alpha, beta

        value, bound = cached
        if bound == "exact":
            return value, alpha, beta

        if bound == "lower":
            alpha = max(alpha, value)
        else:
            beta = min(beta, value)

        if alpha >= beta:
            return value, alpha, beta

        return None, alpha, beta


    def _alpha_beta_search(self, successors, depth: int,
                        alpha: float, beta: float, maximizing: bool) -> float:
        """Évalue les successeurs ordonnés avec élagage alpha-bêta."""
        value = -inf if maximizing else inf

        for _, child in successors:
            child_value = self._minimax(child, depth - 1, alpha, beta)

            if maximizing:
                value = max(value, child_value)
                alpha = max(alpha, value)
            else:
                value = min(value, child_value)
                beta = min(beta, value)

            if alpha >= beta:
                break

        return value


    def _minimax(self, state: GameStateQuoridor, depth: int,
                alpha: float, beta: float) -> float:
        """Évalue un état en tenant compte du cache et des menaces proches."""
        self._check_time()
        alpha_start, beta_start = alpha, beta
        key = self._transposition_key(state, depth)

        cached_value, alpha, beta = self._lookup_transposition(key, alpha, beta)
        if cached_value is not None:
            return cached_value

        if state.is_done():
            value = self._evaluate(state)
        elif depth <= 0:
            if depth == 0 and self._needs_threat_extension(state):
                actions = self._candidate_actions(state)
                maximizing = state.active_player.id == self.id
                successors = self._ordered_successors(state, actions, maximizing)
                value = self._alpha_beta_search(
                    successors, 0, alpha, beta, maximizing
                ) if successors else self._evaluate(state)
            else:
                value = self._evaluate(state)
        else:
            actions = self._candidate_actions(state)
            if not actions:
                value = self._evaluate(state)
            else:
                maximizing = state.active_player.id == self.id
                successors = self._ordered_successors(state, actions, maximizing)
                value = self._alpha_beta_search(successors, depth, alpha, beta, maximizing)

        self._store_transposition(key, value, alpha_start, beta_start)
        return value

    def _needs_threat_extension(self, state: GameStateQuoridor) -> bool:
        """Indique si un niveau supplémentaire est utile près d'un but."""
        return any(
            self._distance(state, player) <= self.THREAT_DISTANCE
            for player in state.players
        )


    def _transposition_key(self, state: GameStateQuoridor, depth: int):
        """Construit une clé représentant entièrement un nœud de recherche."""
        rep = state.rep
        return (
            depth,
            state.active_player.id,
            tuple(sorted(rep.pawn_positions.items())),
            rep.walls,
            tuple(sorted(rep.remaining_walls.items())),
            rep.dimension,
        )

    def _store_transposition(self, key, value: float,
                             alpha_start: float, beta_start: float) -> None:
        """Mémorise une valeur exacte ou une borne sans dépasser la taille limite."""
        if len(self._transposition_table) >= self.MAX_TRANSPOSITION_ENTRIES:
            return
        if value <= alpha_start:
            bound = "upper"
        elif value >= beta_start:
            bound = "lower"
        else:
            bound = "exact"
        self._transposition_table[key] = value, bound
    
    def _get_fast_forward_move(self, state):
        """Avance directement lorsque l'adversaire ne peut plus renverser la course.

        Ce raccourci n'est utilisé que si l'adversaire n'a plus de murs, que le
        chemin frontal est libre et que toutes ses réponses restent sûres.
        """
        own_player = next(player for player in state.players if player.id == self.id)
        opponent = next(player for player in state.players if player.id != self.id)
        
        if state.rep.remaining_walls[opponent.id] != 0:
            return None

        my_row, my_col = state.rep.pawn_positions[self.id]
        opponent_row, opponent_col = state.rep.pawn_positions[opponent.id]

        my_goal = own_player.get_goal_row()

        move_actions = state._legal_moves()

        if not move_actions:
            return None

        forward_action = self._find_forward_action(move_actions, my_row, my_col, my_goal)

        my_distance = self._distance(state, own_player)
        opponent_distance = self._distance(state, opponent)
        
        if my_distance + 3 > opponent_distance:
            return None
        
        if self._players_are_adjacent(my_row, my_col, opponent_row, opponent_col):
            return None
        
        if not self._straight_path_clear(state, own_player):
            return None
        
        if forward_action is None:
            return None

        child = state.apply_action(forward_action)
        child_player = next(p for p in child.players if p.id == self.id)

        if self._distance(child, child_player) != my_distance - 1:
            return None
        
        for reply in child._legal_moves():
            self._check_time()
            reply_state = child.apply_action(reply)

            if reply_state.scores.get(opponent.id) == 1.0:
                return None

            if self._distance(reply_state, opponent) <= my_distance - 1:
                return None
            
        return forward_action


    def _has_crossed_midpoint(self, state, player):
        """Indique si un joueur a atteint la moitié adverse du plateau."""
        row, _ = state.rep.pawn_positions[player.id]
        goal_row = player.get_goal_row()
        midpoint = state.rep.dimension // 2

        if goal_row == 0:
            return row <= midpoint

        return row >= midpoint


    def _find_forward_action(self, move_actions, row, col, goal_row):
        """Retourne, si elle existe, l'action qui avance droit vers le but."""
        direction = -1 if goal_row < row else 1
        forward_position = (row + direction, col)

        for action in move_actions:
            if action.data["destination"] == forward_position:
                return action

        return None


    def _players_are_adjacent(self, my_row, my_col, opponent_row, opponent_col):
        """Vérifie si les deux pions occupent des cases voisines."""
        return (
            abs(my_row - opponent_row)
            + abs(my_col - opponent_col)
            == 1
        )


    def _best_move_by_shortest_path(self, state, move_actions):
        """Trouve le déplacement qui minimise la distance restante de Pascal."""
        best_move = None
        best_distance = inf

        for action in move_actions:
            child = state.apply_action(action)

            child_player = next(
                player for player in child.players
                if player.id == self.id
            )

            distance = self._distance(child, child_player)

            if distance < best_distance:
                best_distance = distance
                best_move = action

        return best_move, best_distance
    
    def _straight_path_clear(self, state, player):
        """Vérifie si la colonne du pion mène directement à sa ligne d'arrivée."""
        row, col = state.rep.pawn_positions[player.id]
        goal_row = player.get_goal_row()

        direction = -1 if goal_row < row else 1

        while row != goal_row:
            next_position = (row + direction, col)

            if state._blocked_by_wall((row, col), next_position):
                return False

            row += direction

        return True


    def _ordered_successors(self, state: GameStateQuoridor, actions,
                            maximizing: bool):
        """Classe les successeurs et conserve les plus prometteurs pour la recherche."""
        self._check_time()
        active = state.active_player
        opponent = next(p for p in state.players if p.id != active.id)

        # Un gain immédiat rend inutile l'évaluation des autres coups.
        for action in actions:
            if action.data["type"] == "move" and action.data["destination"][0] == active.get_goal_row():
                return [(action, state.apply_action(action))]

        opponent_row = state.rep.pawn_positions[opponent.id][0]
        urgent = abs(opponent_row - opponent.get_goal_row()) <= 2

        if urgent:
            candidates = ((a, state.apply_action(a)) for a in actions)
        else:
            candidates = self._targeted_actions(state, actions)

        safe = []
        unsafe = []

        for action, child in candidates:
            self._check_time()

            if urgent and any(
                move.data["destination"][0] == opponent.get_goal_row()
                for move in child._legal_moves()
            ):
                unsafe.append((action, child))
            else:
                safe.append((action, child))

        selected = safe if safe else unsafe

        ranked = []
        for action, child in selected:
            self._check_time()
            ranked.append((action, child, self._evaluate(child)))

        ranked.sort(key=lambda item: item[2], reverse=maximizing)
        width = getattr(self, "_beam_width", self.BEAM_WIDTH)

        return [(action, child) for action, child, _ in ranked[:width]]


    def _targeted_actions(self, state: GameStateQuoridor, actions):
        """Conserve les déplacements et les murs réellement utiles contre le rival.

        Un mur candidat doit couper un de ses plus courts chemins, le ralentir
        et offrir un bénéfice positif après prise en compte de notre détour.
        """
        self._check_time()
        active_player = state.active_player
        target_player = next(
            player for player in state.players if player.id != active_player.id
        )
        target_edges = self._shortest_path_edges(state, target_player)
        own_distance = self._distance(state, active_player)
        opponent_distance = self._distance(state, target_player)

        moves = []
        walls = []
        for action in actions:
            self._check_time()
            if not self._is_wall(action):
                moves.append((action, state.apply_action(action)))
            elif self._wall_blocks_path(action, state, target_edges):
                walls.append(action)

        ranked_walls = []
        for action in walls:
            self._check_time()
            child = state.apply_action(action)
            opponent_delay = self._distance(child, target_player) - opponent_distance
            if opponent_delay <= 0:
                continue

            own_delay = self._distance(child, active_player) - own_distance
            benefit = self._wall_benefit(
                opponent_delay,
                own_delay,
                own_distance,
                opponent_distance,
                state.rep.remaining_walls[active_player.id]
            )
            if benefit > 0:
                ranked_walls.append((benefit, action, child))
                
        ranked_walls.sort(key=lambda item: item[0], reverse=True)

        return moves +  [(action, child) for _, action, child in ranked_walls[:self.TARGETED_WALL_LIMIT]]

    def _shortest_path_edges(self, state: GameStateQuoridor, player):
        """Retourne les arêtes appartenant à au moins un plus court chemin."""
        start = state.rep.pawn_positions[player.id]
        goals = [
            (player.get_goal_row(), col)
            for col in range(state.rep.dimension)
        ]

        def distances_from(sources):
            """Calcule la distance minimale depuis un ensemble de cases."""
            distances = {source: 0 for source in sources}
            queue = deque(sources)
            while queue:
                self._check_time()
                position = queue.popleft()
                for neighbour in state._reachable_neighbours(position):
                    if neighbour not in distances:
                        distances[neighbour] = distances[position] + 1
                        queue.append(neighbour)
            return distances

        from_start = distances_from([start])
        reachable_goals = [goal for goal in goals if goal in from_start]
        if not reachable_goals:
            return frozenset()
        shortest_distance = min(from_start[goal] for goal in reachable_goals)
        to_goal = distances_from(goals)
        edges = set()

        for position, distance in from_start.items():
            self._check_time()
            for neighbour in state._reachable_neighbours(position):
                if (
                    distance + 1 + to_goal.get(neighbour, inf)
                    == shortest_distance
                ):
                    edges.add(frozenset((position, neighbour)))

        return frozenset(edges)

    def _wall_blocks_path(self, action: Action, state: GameStateQuoridor,
                          path_edges) -> bool:
        """Vérifie si un mur coupe l'une des arêtes données."""
        destination = action.data["destination"]
        orientation = (
            Orientation.HORIZONTAL
            if action.data["type"] == "horizontal"
            else Orientation.VERTICAL
        )
        wall = Wall(destination[0], destination[1], orientation)
        return any(
            wall in state._candidate_blocking_walls(*tuple(edge))
            for edge in path_edges
        )
        
    def _is_wall(self, action: Action) -> bool:
        """Indique si une action place un mur horizontal ou vertical."""

        return action.data["type"] in ("horizontal", "vertical")
    
    def _distance(self, state: GameStateQuoridor, player) -> int:
        """Retourne la distance au but en réutilisant les calculs du même état."""
        key = (id(state), player.id)
        cached = self._distance_cache.get(key)

        if cached is not None and cached[0] is state:
            return cached[1]

        distance = self._pawn_aware_distance(state, player)
        self._distance_cache[key] = (state, distance)
        return distance

    def _pawn_aware_distance(self, state: GameStateQuoridor, player) -> int:
        """Calcule une distance qui respecte les règles de saut entre les pions."""
        opponent = next(p for p in state.players if p.id != player.id)
        start = state.rep.pawn_positions[player.id]
        opponent_position = state.rep.pawn_positions[opponent.id]
        queue = deque([(start, 0)])
        visited = {start}

        while queue:
            position, distance = queue.popleft()
            if position[0] == player.get_goal_row():
                return distance

            for neighbour in self._pawn_neighbours(
                state, position, opponent_position
            ):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, distance + 1))

        return state._shortest_path(player)

    def _pawn_neighbours(self, state: GameStateQuoridor, position,
                         opponent_position):
        """Génère les cases accessibles, y compris les sauts et détours diagonaux."""
        row, col = position
        dimension = state.rep.dimension

        for row_delta, col_delta in state.DIRECTIONS:
            adjacent = row + row_delta, col + col_delta
            if not self._inside_board(adjacent, dimension):
                continue
            if state._blocked_by_wall(position, adjacent):
                continue
            if adjacent != opponent_position:
                yield adjacent
                continue

            jump = adjacent[0] + row_delta, adjacent[1] + col_delta
            if (
                self._inside_board(jump, dimension)
                and not state._blocked_by_wall(adjacent, jump)
            ):
                yield jump
                continue

            perpendiculars = (
                ((0, -1), (0, 1))
                if row_delta else ((-1, 0), (1, 0))
            )
            for diagonal_delta in perpendiculars:
                diagonal = (
                    adjacent[0] + diagonal_delta[0],
                    adjacent[1] + diagonal_delta[1],
                )
                if (
                    self._inside_board(diagonal, dimension)
                    and not state._blocked_by_wall(adjacent, diagonal)
                ):
                    yield diagonal

    def _inside_board(self, position, dimension: int) -> bool:
        """Vérifie qu'une position appartient au plateau."""

        return all(0 <= coordinate < dimension for coordinate in position)


    def _evaluate(self, state: GameStateQuoridor) -> float:
        """Estime l'avantage de Pascal à partir de la course et des murs restants."""
        own = next(p for p in state.players if p.id == self.id)
        opp = next(p for p in state.players if p.id != self.id)

        if state.scores.get(self.id) == 1.0:
            return self.WIN_SCORE

        if state.scores.get(opp.id) == 1.0:
            return -self.WIN_SCORE

        my_dist = self._distance(state, own)
        opp_dist = self._distance(state, opp)

        my_walls = state.rep.remaining_walls[self.id]
        opp_walls = state.rep.remaining_walls[opp.id]

        lead = opp_dist - my_dist

        # La différence de distance demeure le facteur principal.
        score = 20.0 * lead

        # Les murs ont moins de valeur lorsque la partie approche de sa fin.
        wall_weight = 2.0 if min(my_dist, opp_dist) > 5 else 0.8
        score += wall_weight * (my_walls - opp_walls)

        # Le joueur actif peut immédiatement convertir une partie de son avantage.
        if state.active_player.id == self.id:
            score += 3.0
        else:
            score -= 3.0

        # Une différence de distance devient critique près d'une ligne d'arrivée.
        if my_dist <= 4 or opp_dist <= 4:
            score += 8.0 * lead

        # Le terme quadratique distingue plus nettement les avances importantes.
        if lead > 0:
            score += 2.0 * lead * lead
        elif lead < 0:
            score -= 2.0 * lead * lead

        return score
    
    def _wall_benefit(self, opponent_delay, own_delay,
                  my_dist, opp_dist, my_walls):
        """Mesure le gain net d'un mur avant de l'admettre dans la recherche."""
        lead = opp_dist - my_dist

        benefit = opponent_delay - 1.5 * own_delay

        # Poser un mur coûte aussi le déplacement qui aurait pu être joué.
        benefit -= 1.0

        # Les derniers murs sont conservés pour une éventuelle urgence.
        if my_walls <= 2:
            benefit -= 0.5

        # Une avance confortable réduit l'intérêt de dépenser un mur.
        if lead >= 3:
            benefit -= 1.0

        return benefit
    
    
    def _tactical_action(self, state: GameStateQuoridor, actions):
        """Joue une victoire immédiate ou neutralise une victoire adverse au prochain tour."""
        own_player = next(p for p in state.players if p.id == self.id)
        opponent = next(p for p in state.players if p.id != self.id)

        # Une victoire légale est jouée sans lancer la recherche générale.
        for action in state._legal_moves():
            if action.data["destination"][0] == own_player.get_goal_row():
                return action

        # Au-delà de deux lignes, même un saut ne permet pas d'atteindre le but.
        opponent_row = state.rep.pawn_positions[opponent.id][0]
        if abs(opponent_row - opponent.get_goal_row()) > 2:
            return None

        moves = state._legal_moves()
        threat_exists = False
        
        for move in moves:
            self._check_time()
            child = state.apply_action(move)

            if any(
                reply.data["destination"][0] == opponent.get_goal_row()
                for reply in child._legal_moves()
            ):
                threat_exists = True
                break
            
        if not threat_exists:
            return None

        best_action = None
        best_score = -inf
            
        for action in actions:
            self._check_time()
            child = state.apply_action(action)

            opponent_can_win = any(
                reply.data["destination"][0] == opponent.get_goal_row()
                for reply in child._legal_moves()
            )

            if opponent_can_win:
                continue

            score = self._evaluate(child)

            if score > best_score:
                best_score = score
                best_action = action

        return best_action
    
    def _search_settings(self, state: GameStateQuoridor, remaining_time: float):
        """Adapte la profondeur et la largeur au temps et au nombre de murs."""
        walls = sum(state.rep.remaining_walls.values())

        if remaining_time < 10:
            return 2, 4
        if walls >= 12:
            return 3, 5
        if walls >= 5:
            return 4, 6
        return 5, 8
    
    
    def _candidate_actions(self, state: GameStateQuoridor):
        """Génère les déplacements et un ensemble restreint de murs pertinents."""
        self._check_time()

        moves = state._legal_moves()
        active = state.active_player
        opponent = next(p for p in state.players if p.id != active.id)

        if state.rep.remaining_walls[active.id] == 0:
            return moves

        opponent_row = state.rep.pawn_positions[opponent.id][0]

        # Près du but adverse, aucun mur légal ne doit être écarté trop tôt.
        if abs(opponent_row - opponent.get_goal_row()) <= 2:
            return moves + state._legal_walls()

        # Sinon, seuls les murs coupant un plus court chemin sont envisagés.
        edges = self._shortest_path_edges(state, opponent)
        wall_set = set()

        for edge in edges:
            self._check_time()
            wall_set.update(state._candidate_blocking_walls(*tuple(edge)))

        walls = []
        for wall in wall_set:
            self._check_time()

            if state._is_wall_legal(wall):
                walls.append(StatelessAction({
                    "type": "horizontal" if wall.orientation == Orientation.HORIZONTAL else "vertical",
                    "destination": (wall.row, wall.col)
                }))

        return moves + walls



