"""Model routes inherit each unset field from the required default."""

from __future__ import annotations

from typing import Annotated

import pydantic
import pydantic.fields

from agent6 import json_shape, kinds
from agent6.config import harness_config, provider_config, validation

# The schema of every role the operator adds.
ADDED_ROLE = pydantic.fields.FieldInfo(
    annotation=harness_config.RoleModel,
    default=None,
    description=(
        "model for a session, reviewer, child or judge that names this role (`--model`, "
        "`review.reviewers[].model`, the `parallel` tool, `harness.parallel.judges`); "
        "`agent6 model <name> PROVIDER/MODEL` adds one; the name starts with an ASCII letter, "
        "then holds only ASCII letters, digits, `-` and `_`, and is not `all`; unset fields take "
        "`models.default`"
    ),
)


def _with_route(data: object) -> object:
    """Split a role table's `model` into the provider and model id a resolved role holds.

    Args:
        data: The settings table or resolved role.

    Returns:
        The resolved role fields, or the object unchanged.

    Raises:
        pydantic.ValidationError: An unqualified route.
    """
    if not validation.is_input_dict(data) or not isinstance(model := data.get("model"), str):
        return data
    try:
        route = validation.model_route(model)
    except ValueError as exc:
        # Writers validate the leaf even when a higher layer masks it.
        error = pydantic.ValidationError.from_exception_data(
            "ModelsConfig",
            [{"type": "value_error", "loc": ("model",), "input": model, "ctx": {"error": exc}}],
        )
        raise error from exc
    return {**data, "provider": route.provider, "model": route.model}


_AddedRole = Annotated[harness_config.RoleModel, pydantic.BeforeValidator(_with_route)]


def _added_role_refusal(role: str, data: object) -> str:
    """Return why an added role's name or split route does not load, or ""."""
    if refusal := provider_config.role_name_refusal(role):
        return refusal
    try:
        validation.refuse_split_model(data, f"models.{role}")
    except ValueError as exc:
        return str(exc)
    return ""


class ModelsConfig(pydantic.BaseModel):
    """The `[models]` table: a qualified model route per role.

    Every other table is a role the operator added; a role refuses a key it does not hold.
    `Config.require_runnable` requires `default` before any model call.
    Each role inherits its unset fields directly from `default`.
    """

    model_config = validation.MODEL_CONFIG | pydantic.ConfigDict(extra="allow")

    # Pydantic's way to type the tables a model does not declare.
    __pydantic_extra__: dict[str, _AddedRole] = pydantic.Field(init=False)  # pyrefly: ignore[bad-override-mutable-attribute]

    _baseline: ModelsConfig | None = pydantic.PrivateAttr(default=None)
    # The role a launch or `--model` replaced, and the role whose settings stand there.
    _driver: tuple[str, str] | None = pydantic.PrivateAttr(default=None)

    default: harness_config.RoleModel | None = pydantic.Field(
        default=None,
        description=(
            "required route for every model call; set with `agent6 model default PROVIDER/MODEL`; "
            "the only fallback for each role's unset fields"
        ),
    )
    helper: harness_config.RoleModel | None = pydantic.Field(
        default=None,
        description=(
            "model for helper summaries (`compaction.summarizer`), gisting "
            "(`compaction.elision_gists`), and "
            "verify-command inference; unset fields take `models.default`"
        ),
    )
    worker: harness_config.RoleModel | None = pydantic.Field(
        default=None,
        description=(
            "model for `agent6 run`, `agent6 ask`, their resumes, machine agent states and the "
            "model-written squash message; unset fields take `models.default`"
        ),
    )
    reviewer: harness_config.RoleModel | None = pydantic.Field(
        default=None,
        description=(
            "model for in-loop reviewers without a route, the `sessions compare` and "
            "`--parallel` judge, and `sessions review`; unset fields take `models.default`"
        ),
    )
    planner: harness_config.RoleModel | None = pydantic.Field(
        default=None,
        description=(
            "model for `agent6 plan` and plan resumes; unset fields take `models.default`"
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _check_added_roles(cls, data: object) -> object:
        """Refuse each added role whose name or split route does not load.

        Args:
            data: The raw `[models]` table, or a validated one.

        Returns:
            The object unchanged.

        Raises:
            pydantic.ValidationError: Each refused role, at its key.
        """
        if validation.is_input_dict(data):
            added = {role: v for role, v in data.items() if role not in kinds.BUILTIN_ROLES}
            refusals = (
                ((role,), entry, why)
                for role, entry in added.items()
                if (why := _added_role_refusal(str(role), entry))
            )
            validation.refuse_at_keys(cls.__name__, refusals)
        return data

    @pydantic.field_validator(*kinds.BUILTIN_ROLES, mode="before")
    @classmethod
    def _parse_route(cls, data: object, info: pydantic.ValidationInfo) -> object:
        """Resolve a built-in role's scalar route while accepting resolved objects internally.

        Args:
            data: The settings table or resolved role.
            info: The role's field name.

        Returns:
            The resolved role fields, the object unchanged, or None for an empty table.

        Raises:
            ValueError: A split route.
            pydantic.ValidationError: An unqualified route.
        """
        validation.refuse_split_model(data, f"models.{info.field_name}")
        return None if data == {} else _with_route(data)

    @pydantic.model_serializer(mode="wrap")
    def _serialize_settings(
        self, handler: pydantic.SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Keep unset fields absent so config copies preserve inheritance.

        Args:
            handler: Pydantic's serializer.

        Returns:
            Only the fields each role explicitly sets.

        Raises:
            TypeError: The serializer did not return a table.
        """
        data: object = handler(self)
        if not json_shape.is_object(data):
            raise TypeError("Serialized model settings must be a table")
        for role, entry in self.roles.items():
            if entry is not None and json_shape.is_object(fields := data.get(role)):
                data[role] = {
                    field: value
                    for field, value in fields.items()
                    if field in entry.model_fields_set
                }
        return data

    @property
    def roles(self) -> dict[str, harness_config.RoleModel | None]:
        """Every role of this config by name, sorted; None for a built-in role no layer sets."""
        found: dict[str, harness_config.RoleModel | None] = {
            role: getattr(self, role) for role in kinds.BUILTIN_ROLES
        }
        # Not by attribute: an added role can have a method's name, such as `copy`.
        found.update(self.__pydantic_extra__)
        return {role: found[role] for role in sorted(found)}

    @property
    def baseline(self) -> ModelsConfig:
        """The roles that rosters and snapshots inherit, before a launch selects its driver."""
        return self._baseline or self

    def driver_role(self, role: str) -> str:
        """Return the role whose settings stand under a role: the driver's own name, or the role."""
        return self._driver[1] if self._driver and self._driver[0] == role else role

    def with_driver(
        self, role: kinds.BuiltinRole, settings: kinds.ModelSettings, *, driver_role: str
    ) -> ModelsConfig:
        """Apply the launch settings to one role without changing the roster's defaults.

        Args:
            role: The driving role.
            settings: The complete settings for this execution: the role inherits none.
            driver_role: The role that names those settings.

        Returns:
            The roles with the selected driver.
        """
        entry = harness_config.RoleModel(
            provider=settings.route.provider,
            model=settings.route.model,
            effort=settings.effort or "auto",
            temperature=settings.temperature,
            verify=settings.verify,
            decompose=settings.decompose,
            task_checkoff=settings.task_checkoff,
            settled_notice_after_turns=settings.settled_notice_after_turns,
            stagnation_notice_after_s=settings.stagnation_notice_after_s,
            task_finish_retries=settings.task_finish_retries,
            task_stuck_notice_after_turns=settings.task_stuck_notice_after_turns,
        )
        models = self.baseline.model_copy(update={role: entry})
        models._baseline = self.baseline
        models._driver = (role, driver_role)
        return models

    def configured(self) -> dict[str, harness_config.RoleModel]:
        """Return explicitly named routes with their effective settings."""
        return {
            role: resolved
            for role, entry in self.roles.items()
            if entry is not None and entry.model and (resolved := self.resolve(role)) is not None
        }

    def effective(self, role: str) -> harness_config.RoleModel:
        """Resolve each unset field from `default`, never from another role.

        Args:
            role: The role.

        Returns:
            The role, whose route is empty when neither sets one; a field neither sets holds
            its own default.
        """
        base = self.default.model_dump(exclude_unset=True) if self.default is not None else {}
        entry = self.roles[role]
        if entry is not None:
            base.update(entry.model_dump(exclude_unset=True))
        return harness_config.RoleModel.model_validate(_with_route(base))

    def resolve(self, role: str) -> harness_config.RoleModel | None:
        """Return the effective role, or None when it has no route."""
        found = self.effective(role)
        return found if found.model else None

    def resolve_reviewer(
        self, entry: harness_config.ReviewerConfig
    ) -> harness_config.RoleModel | None:
        """Resolve a roster entry over the configured roles, never over a session's driver.

        Args:
            entry: The entry, whose own effort stands above its role's.

        Returns:
            The settings of the entry's role, on the entry's route when it names one; None when
            no route is named, or when this part of a config lacks the role.
        """
        roster = self.baseline
        found = roster.resolve(entry.role) if entry.role in roster.roles else None
        own: dict[str, object] = {"effort": entry.effort} if entry.effort is not None else {}
        if entry.model is not None and "/" in entry.model:
            route = validation.model_route(entry.model)
            own |= {"provider": route.provider, "model": route.model}
            found = found or harness_config.RoleModel()
        return found.model_copy(update=own) if found is not None else None

    def source_role(self, role: str, field: str = "model") -> str:
        """Return the role that supplies a leaf, so provenance names the key written.

        Args:
            role: The role.
            field: The leaf name.

        Returns:
            The role whose settings stand there when it sets the field, else `default`. A
            launch's role that this config lacks set each of its fields.
        """
        name, roles = self.driver_role(role), self.baseline.roles
        if self._driver and name not in roles:
            return name
        entry = roles[name]
        return name if entry is not None and field in entry.model_fields_set else "default"


def schema_field(model: type[pydantic.BaseModel], name: str) -> pydantic.fields.FieldInfo | None:
    """Return the schema of a config table's key, a role the operator adds included.

    Args:
        model: The table's model.
        name: The key.

    Returns:
        The field, or None for a key the table refuses.
    """
    if name not in model.model_fields and issubclass(model, ModelsConfig):
        return ADDED_ROLE
    return model.model_fields.get(name)
