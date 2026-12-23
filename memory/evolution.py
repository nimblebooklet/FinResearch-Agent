"""记忆演化操作：ADD / NOOP / MERGE / UPDATE / SUPERSEDE / DELETE。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from memory.extractor import MemoryProposal
from memory.schema import SemanticMemory, new_id, now_iso
from memory.store import MemoryStore


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def dedupe_key(category: str, key: str, value: str, scope: dict | None = None) -> str:
    base = _digest(f"{category}|{key}|{value}")
    companies = sorted((scope or {}).get("companies", []))
    return base + ":" + _digest("|".join(companies)) if companies else base


SINGLE_VALUE_KEYS = (
    "report_scope",
    "format",
    "answer_order",
    "citations",
    "verbosity",
    "report_length",
    "note",
)


@dataclass
class EvolutionResult:
    operations: list[dict[str, Any]] = field(default_factory=list)
    memories: list[SemanticMemory] = field(default_factory=list)


class MemoryEvolution:
    """把带来源的候选写入记忆库；所有操作保留可解释的审计记录。"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def _op(self, op: str, memory: SemanticMemory, **extra: Any) -> dict[str, Any]:
        return {
            "op": op,
            "memory_id": memory.memory_id,
            "category": memory.category,
            "key": memory.key,
            "value": memory.value,
            **extra,
        }

    def add_proposal(
        self,
        user_id: str,
        proposal: MemoryProposal,
        *,
        source_message_ids: tuple[str, ...] = (),
        source_episode_ids: tuple[str, ...] = (),
        applicable_scope: dict[str, Any] | None = None,
        source_type: str = "user_explicit",
        embedding: tuple[float, ...] | None = None,
        explicit: bool = True,
        session_id: str = "",
        dedupe_extra: str = "",
    ) -> EvolutionResult:
        """新增或演化一条原子语义记忆。"""
        out = EvolutionResult()
        value = proposal.value
        applicable_scope = dict(applicable_scope or {})
        dedupe = dedupe_key(proposal.category, proposal.key, value, applicable_scope)
        if dedupe_extra:
            dedupe += ":" + _digest(dedupe_extra)
        stamped = now_iso()
        # 删除过的同一偏好不能由旧窗口/自动提取复活；用户当前明确重说可以恢复。
        blocked = any(
            t["category"] == proposal.category and t["key"] == proposal.key and t["value"] == value
            for t in self.store.tombstones(user_id)
        )
        if blocked and not explicit:
            out.operations.append(
                {
                    "op": "NOOP",
                    "reason": "tombstoned",
                    "category": proposal.category,
                    "key": proposal.key,
                    "value": value,
                }
            )
            return out
        if blocked and explicit:
            self.store.remove_tombstone(user_id, proposal.category, proposal.key, value)

        # 兼容旧库中尚未区分公司的偏好键，首次遇到时迁至对应范围。
        if not dedupe_extra:
            legacy_key = dedupe_key(proposal.category, proposal.key, value)
            legacy = self.store.find_semantic_dedupe(user_id, legacy_key)
            if legacy and legacy.applicable_scope.get("companies"):
                scoped_key = dedupe_key(legacy.category, legacy.key, value, legacy.applicable_scope)
                self.store.update_semantic(
                    SemanticMemory(**{**legacy.to_dict(), "dedupe_key": scoped_key})
                )
        existing = self.store.find_semantic_dedupe(user_id, dedupe)
        if existing and existing.status == "active":
            out.operations.append(self._op("NOOP", existing, reason="duplicate"))
            out.memories.append(existing)
            return out
        if existing and existing.status == "superseded":
            current_same = [
                m
                for m in self.store.semantics(user_id, status="active")
                if m.category == proposal.category and m.key == proposal.key
                and m.applicable_scope == applicable_scope
            ]
            updated = SemanticMemory(
                **{
                    **existing.to_dict(),
                    "status": "active",
                    "superseded_by": None,
                    "updated_at": stamped,
                    "source_message_ids": tuple(
                        dict.fromkeys((*existing.source_message_ids, *source_message_ids))
                    ),
                    "applicable_scope": applicable_scope or existing.applicable_scope,
                    "embedding": embedding or existing.embedding,
                }
            )
            self.store.update_semantic(updated)
            out.operations.append(self._op("UPDATE", updated, reason="reactivate"))
            if proposal.key in SINGLE_VALUE_KEYS:
                for old in current_same:
                    old_doc = old.to_dict()
                    old_doc.update(
                        status="superseded", superseded_by=updated.memory_id,
                        updated_at=stamped,
                    )
                    self.store.update_semantic(SemanticMemory(**old_doc))
                    out.operations.append(
                        self._op("SUPERSEDE", old, superseded_by=updated.memory_id)
                    )
            out.memories.append(updated)
            return out

        current_same = [
            m
            for m in self.store.semantics(user_id, status="active")
            if m.category == proposal.category and m.key == proposal.key
            and m.applicable_scope == applicable_scope
        ]
        new = SemanticMemory(
            memory_id=new_id("mem"),
            user_id=user_id,
            category=proposal.category,
            key=proposal.key,
            value=value,
            applicable_scope=applicable_scope,
            source_type=source_type,
            source_episode_ids=tuple(source_episode_ids),
            source_message_ids=tuple(source_message_ids),
            importance=proposal.importance,
            confidence=proposal.confidence,
            status="active",
            embedding=embedding,
            created_at=stamped,
            updated_at=stamped,
            dedupe_key=dedupe,
        )
        self.store.add_semantic(new)
        out.operations.append(self._op("ADD", new))
        out.memories.append(new)
        # 同一个偏好 key 的新值替代旧值；兴趣 focus 属于可并存的多值集合。
        if new.key in SINGLE_VALUE_KEYS:
            for old in current_same:
                old_doc = old.to_dict()
                old_doc.update(status="superseded", superseded_by=new.memory_id, updated_at=stamped)
                self.store.update_semantic(SemanticMemory(**old_doc))
                out.operations.append(self._op("SUPERSEDE", old, superseded_by=new.memory_id))
        return out

    def merge(
        self,
        user_id: str,
        memory_ids: list[str],
        *,
        new_episode_ids: tuple[str, ...] = (),
        new_message_ids: tuple[str, ...] = (),
        addition: str = "",
    ) -> EvolutionResult:
        """合并兼容记忆：保留最早记录，并集来源与适用范围，其余标记 superseded。"""
        out = EvolutionResult()
        active = [
            m
            for m in (self.store.semantic(user_id, mid) for mid in memory_ids)
            if m and m.status == "active"
        ]
        if not active:
            return out
        first = active[0]
        if addition and addition not in first.value:
            value = first.value + "；" + addition
        else:
            value = first.value
        merged = SemanticMemory(
            **{
                **first.to_dict(),
                "value": value,
                "source_episode_ids": tuple(
                    dict.fromkeys((*first.source_episode_ids, *new_episode_ids))
                ),
                "source_message_ids": tuple(
                    dict.fromkeys((*first.source_message_ids, *new_message_ids))
                ),
                "updated_at": now_iso(),
            }
        )
        self.store.update_semantic(merged)
        out.operations.append(self._op("MERGE", merged, merged_ids=[m.memory_id for m in active]))
        for other in active[1:]:
            doc = other.to_dict()
            doc.update(status="superseded", superseded_by=merged.memory_id, updated_at=now_iso())
            self.store.update_semantic(SemanticMemory(**doc))
            out.operations.append(self._op("SUPERSEDE", other, superseded_by=merged.memory_id))
        out.memories.append(merged)
        return out

    def update_value(
        self,
        user_id: str,
        memory_id: str,
        value: str,
        *,
        embedding: tuple[float, ...] | None = None,
    ) -> EvolutionResult:
        """管理接口：原记录内更新；不产生新的活动重复记忆。"""
        out = EvolutionResult()
        memory = self.store.semantic(user_id, memory_id)
        if memory is None:
            raise KeyError("记忆不存在或不属于当前用户")
        new_dedupe = dedupe_key(memory.category, memory.key, value, memory.applicable_scope)
        duplicate = self.store.find_semantic_dedupe(user_id, new_dedupe)
        if duplicate is not None and duplicate.memory_id != memory_id:
            if duplicate.status != "superseded":
                raise ValueError("已有相同值记忆，不能重复更新")
            # 历史 superseded 行仍占唯一 dedupe 键；给它换一个归档键，保留审计但不参与去重。
            archived = duplicate.to_dict()
            archived["dedupe_key"] = f"archived:{duplicate.memory_id}:{duplicate.dedupe_key}"
            self.store.update_semantic(SemanticMemory(**archived))
        other_same = [
            m
            for m in self.store.semantics(user_id, status="active")
            if m.category == memory.category and m.key == memory.key
            and m.memory_id != memory_id and m.applicable_scope == memory.applicable_scope
        ]
        stamped = now_iso()
        updated = SemanticMemory(
            **{
                **memory.to_dict(),
                "value": value,
                "dedupe_key": new_dedupe,
                "embedding": embedding if embedding is not None else memory.embedding,
                "updated_at": stamped,
            }
        )
        self.store.update_semantic(updated)
        out.operations.append(self._op("UPDATE", updated))
        if memory.key in SINGLE_VALUE_KEYS:
            for old in other_same:
                doc = old.to_dict()
                doc.update(status="superseded", superseded_by=updated.memory_id,
                           updated_at=stamped)
                self.store.update_semantic(SemanticMemory(**doc))
                out.operations.append(self._op("SUPERSEDE", old,
                                               superseded_by=updated.memory_id))
        out.memories.append(updated)
        return out

    def supersede(self, user_id: str, old_id: str, new_id_: str) -> EvolutionResult:
        out = EvolutionResult()
        old = self.store.semantic(user_id, old_id)
        if old is None:
            raise KeyError("记忆不存在或不属于当前用户")
        doc = old.to_dict()
        doc.update(status="superseded", superseded_by=new_id_, updated_at=now_iso())
        updated = SemanticMemory(**doc)
        self.store.update_semantic(updated)
        out.operations.append(self._op("SUPERSEDE", updated, superseded_by=new_id_))
        return out

    def delete(self, user_id: str, memory_id: str) -> EvolutionResult:
        """硬删除语义行及主题关联，并写墓碑阻止从旧消息自动复活。"""
        out = EvolutionResult()
        memory = self.store.semantic(user_id, memory_id)
        if memory is None:
            raise KeyError("记忆不存在或不属于当前用户")
        self.store.delete_semantic(user_id, memory_id)
        self.store.add_tombstone(
            user_id, memory.category, memory.key, memory.value, reason="user_deleted"
        )
        out.operations.append(self._op("DELETE", memory))
        return out
