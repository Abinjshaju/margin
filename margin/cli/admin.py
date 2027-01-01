"""Library and API key administration CLI handlers."""

from __future__ import annotations

import argparse
import sys
from uuid import UUID

import asyncpg

from margin.access import SHARED_GROUP
from margin.errors import InvalidRequest, NotFound
from margin.storage import keys, libraries, response_cache


def register_admin_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    lib_parser = subparsers.add_parser("library", help="Manage document libraries")
    lib_sub = lib_parser.add_subparsers(dest="library_command", required=True)
    lib_create = lib_sub.add_parser("create", help="Create a library")
    lib_create.add_argument("name", help="Unique library name")
    lib_sub.add_parser("list", help="List libraries")
    lib_delete = lib_sub.add_parser("delete", help="Delete an empty library")
    lib_delete.add_argument("name", help="Library name")

    key_parser = subparsers.add_parser("key", help="Manage library API keys")
    key_sub = key_parser.add_subparsers(dest="key_command", required=True)
    key_create = key_sub.add_parser("create", help="Create an API key for a library")
    key_create.add_argument("library", help="Library name")
    key_create.add_argument("--write", action="store_true", help="Grant write permission")
    key_create.add_argument(
        "--group",
        action="append",
        default=[],
        help="Also open documents of this access group; repeat for more",
    )
    key_create.add_argument(
        "--only-groups",
        action="store_true",
        help="Open the named groups only, not the documents shared with the whole library",
    )
    key_list = key_sub.add_parser("list", help="List API keys for a library")
    key_list.add_argument("library", help="Library name")
    key_revoke = key_sub.add_parser("revoke", help="Revoke an API key by ID")
    key_revoke.add_argument("id", help="Key UUID")

    cache_parser = subparsers.add_parser("cache", help="Look at or empty the response cache")
    cache_sub = cache_parser.add_subparsers(dest="cache_command", required=True)
    for name, text in (
        ("show", "Show how many responses are stored and how often they were used"),
        ("clear", "Forget all stored responses of a library"),
    ):
        command = cache_sub.add_parser(name, help=text)
        command.add_argument("library", help="Library name")


async def _library_id(pool: asyncpg.Pool, name: str) -> UUID:
    library_id = await libraries.find(pool, name)
    if library_id is None:
        raise NotFound(f"Library {name!r} not found")
    return library_id


async def handle_library(args: argparse.Namespace, pool: asyncpg.Pool) -> int:
    if args.library_command == "create":
        library_id = await libraries.create(pool, args.name)
        print(f"Created library {args.name} ({library_id})", file=sys.stderr)
        return 0
    if args.library_command == "list":
        for lib in await libraries.list_all(pool):
            print(f"{lib.library_id}\t{lib.name}")
        return 0
    if args.library_command == "delete":
        await libraries.delete(pool, args.name)
        print(f"Deleted library {args.name}", file=sys.stderr)
        return 0
    return 1


async def handle_key(args: argparse.Namespace, pool: asyncpg.Pool) -> int:
    if args.key_command == "create":
        if args.only_groups and not args.group:
            raise InvalidRequest("--only-groups needs at least one --group")
        shared = [] if args.only_groups else [SHARED_GROUP]
        library_id = await _library_id(pool, args.library)
        created = await keys.create(
            pool, library_id, can_write=bool(args.write), access=[*shared, *args.group]
        )
        mode = "read+write" if args.write else "read"
        print(f"Created {mode} key {created.key_id} for {args.library}", file=sys.stderr)
        print(created.secret)
        return 0
    if args.key_command == "list":
        library_id = await _library_id(pool, args.library)
        for rec in await keys.list_for_library(pool, library_id):
            perm = "write" if rec.can_write else "read"
            state = f"revoked {rec.revoked_at.isoformat()}" if rec.revoked_at else "active"
            print(f"{rec.key_id}\t{perm}\t{state}\t{','.join(rec.access)}")
        return 0
    if args.key_command == "revoke":
        key_id = UUID(args.id)
        if not await keys.revoke(pool, key_id):
            raise NotFound(f"Active key {key_id} not found")
        print(f"Revoked key {key_id}", file=sys.stderr)
        return 0
    return 1


async def handle_cache(args: argparse.Namespace, pool: asyncpg.Pool) -> int:
    library_id = await _library_id(pool, args.library)
    if args.cache_command == "clear":
        removed = await response_cache.clear(pool, library_id)
        print(f"Forgot {removed} stored responses of {args.library}", file=sys.stderr)
        return 0
    for row in await response_cache.usage(pool, library_id):
        print(f"{row.kind}\t{row.entries} stored\t{row.hits} reused")
    return 0
