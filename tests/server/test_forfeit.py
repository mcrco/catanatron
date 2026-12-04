"""Forfeits: a seat gives its game up, the room ends as a void that names it
and blames nobody, and the game list counts a game of two as the other
seat's. Only where nobody else's game is cut short."""

import asyncio
import json
import time
import urllib.request

import pytest

from catanatron.server.client import create_room
from catanatron.server.room import RoomError

from tests.server.helpers import bot_client, join_request, next_body, raw_connect, run, serving

TOKEN = "t" * 32
SLOW = {"decision_timeout_ms": 600_000}


def _get(base, path):
    with urllib.request.urlopen(base.replace("ws://", "http://") + path) as reply:
        return json.loads(reply.read())


def _slow(decide):
    """A seat that thinks a little, so the game is still going when it is given up."""

    def slow(view, playable_actions):
        time.sleep(0.02)
        return decide(view, playable_actions)

    return slow


async def _seated(live, count):
    while sum(1 for s in live.seats if s.connected) < count:
        await asyncio.sleep(0.02)


async def _playing(live):
    while live.status != "playing":
        await asyncio.sleep(0.02)


def test_a_forfeit_ends_a_game_of_two_for_the_other_seat(tmp_path, monkeypatch):
    monkeypatch.setenv("CATANATRON_HOUSE_TOKEN", TOKEN)

    async def scenario():
        async with serving(house_token=TOKEN, archive_dir=str(tmp_path)) as (server, base):
            room = await create_room(base, {"num_players": 2, **SLOW}, [None, None])
            url = f"{base}/room/{room['id']}"
            live = server.rooms[room["id"]]
            bot, decide = bot_client(url)
            house = asyncio.create_task(bot.play(decide))
            await _seated(live, 1)
            monkeypatch.delenv("CATANATRON_HOUSE_TOKEN")
            person, decide = bot_client(url, spec="R")
            person.name = "ada"
            task = asyncio.create_task(person.play(_slow(decide)))
            await _playing(live)
            await person.forfeit()
            mine, theirs = await asyncio.wait_for(asyncio.gather(task, house), 30)
            listed = await asyncio.to_thread(_get, base, "/api/games")
            replay = await asyncio.to_thread(_get, base, f"/api/games/{listed['games'][0]['game_id']}")
            return live, mine, theirs, listed["games"], replay

    live, mine, theirs, games, replay = run(scenario())
    assert live.status == "aborted" and live.describe()["forfeit"] == live.forfeit
    for result in (mine, theirs):
        assert result.aborted["reason"] == f"{mine.color} forfeited" and result.aborted["blame"] == []
        assert result.report.verdict == "VOID", result.report.errors  # the chain itself checks out
    assert len(games) == 1 and games[0]["winner"] == theirs.color
    assert [s.get("forfeit", False) for s in games[0]["seats"]] == [s["color"] == mine.color for s in games[0]["seats"]]
    assert replay["game"]["winner"] == theirs.color


def test_a_forfeit_is_refused_where_other_people_play_and_taken_among_bots(monkeypatch):
    monkeypatch.setenv("CATANATRON_HOUSE_TOKEN", TOKEN)

    async def table(server, base, people):
        """A house game of three: one house seat and `people` people (the rest more house seats)."""
        monkeypatch.setenv("CATANATRON_HOUSE_TOKEN", TOKEN)
        room = await create_room(base, {"num_players": 3, **SLOW}, [None] * 3)
        url = f"{base}/room/{room['id']}"
        live = server.rooms[room["id"]]
        tasks, clients = [], []
        for index in range(3):
            if index == 3 - people:
                monkeypatch.delenv("CATANATRON_HOUSE_TOKEN")
            client, decide = bot_client(url)
            tasks.append(asyncio.create_task(client.play(_slow(decide))))
            clients.append(client)
            await _seated(live, index + 1)
        await _playing(live)
        return live, clients, tasks

    async def scenario():
        async with serving(house_token=TOKEN) as (server, base):
            live, clients, tasks = await table(server, base, people=2)
            seat = next(s for s in live.seats if s.public_key == clients[-1].key.public_hex)
            with pytest.raises(RoomError, match="still playing"):
                live.on_forfeit(seat, seat.outbox.peer)
            crowded = live.status
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            live, clients, tasks = await table(server, base, people=1)
            await clients[-1].forfeit()
            results = await asyncio.wait_for(asyncio.gather(*tasks), 30)
            return crowded, live, results

    crowded, live, results = run(scenario())
    assert crowded == "playing"
    assert live.status == "aborted" and live.forfeit is not None
    assert all(r.aborted["reason"] == f"{results[-1].color} forfeited" for r in results)


def test_there_is_nothing_to_forfeit_before_the_game():
    async def scenario():
        async with serving() as (server, base):
            room = await create_room(base, {"num_players": 2}, [None, None])
            url = f"{base}/room/{room['id']}"
            ws, hello = await raw_connect(url)
            await ws.send(json.dumps({"type": "forfeit"}))
            unseated = await next_body(ws, "error")
            request, _, _ = join_request(hello)
            await ws.send(json.dumps(request))
            await next_body(ws, "joined")
            await ws.send(json.dumps({"type": "forfeit"}))
            waiting = await next_body(ws, "error")
            await ws.close()
            return unseated, waiting, server.rooms[room["id"]].status

    unseated, waiting, status = run(scenario())
    assert unseated["code"] == "bad_request"
    assert waiting["code"] == "no_game"
    assert status == "waiting"
