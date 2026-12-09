import pytest

from anymol import MolView


def test_representation_lifecycle_before_display_and_owned_inputs():
    view = MolView()
    assert view._representations == {"revision": 0, "keep_defaults": False, "items": []}
    selection = [{"resid": 42, "polymer_only": True, "chain": None}]
    params = {"typeParams": {"sizeFactor": 0.5}, "colorParams": {"domain": [0, 50]}}
    view.set_representations(
        [
            {"selection": "all", "type": "cartoon", "color_theme": "chain-id"},
            {
                "selection": selection,
                "type": "ball-and-stick",
                "color": "#ff8800",
                "opacity": 0.6,
            },
            {
                "selection": "all",
                "type": "spacefill",
                "color_theme": "uncertainty",
                "params": params,
            },
            {"selection": "all", "type": "blob-surface"},
        ]
    )
    assert view.status == "pending"
    assert view._representations["keep_defaults"] is False
    items = view._representations["items"]
    assert items[1] == {
        "type": "ball-and-stick",
        "selection": [{"resid": 42, "polymer_only": True}],
        "color": 0xFF8800,
        "color_theme": None,
        "opacity": 0.6,
        "params": {},
    }
    # The view keeps copies, so later changes to the inputs change nothing.
    selection[0]["resid"] = 7
    params["typeParams"]["sizeFactor"] = 10
    params["colorParams"]["domain"][1] = 100
    assert items[1]["selection"] == [{"resid": 42, "polymer_only": True}]
    assert items[2]["params"] == {
        "typeParams": {"sizeFactor": 0.5},
        "colorParams": {"domain": [0, 50]},
    }
    # Normalized entries are valid input, and an equal list still reaches the frontend.
    previous = view._representations
    view.set_representations(previous["items"])
    assert view._representations["items"] == previous["items"]
    assert view._representations["revision"] == previous["revision"] + 1
    view.set_representations(
        [
            {"selection": "all", "type": "ball-and-stick", "carbon_color": "#54a24b"},
            {
                "selection": "all",
                "type": "putty",
                "color_theme": "uncertainty",
                "color_domain": (0.5, 4.0),
            },
        ],
        keep_defaults=True,
    )
    assert [item["type"] for item in view._representations["items"]] == [
        "ball-and-stick",
        "putty",
    ]
    assert view._representations["items"][0]["color_theme"] == "element-symbol"
    assert view._representations["items"][0]["params"] == {
        "colorParams": {
            "carbonColor": {"name": "uniform", "params": {"value": 0x54A24B}}
        }
    }
    assert view._representations["items"][1]["params"] == {
        "colorParams": {"domain": [0.5, 4.0]}
    }
    assert view._representations["keep_defaults"] is True


def test_invalid_representations_leave_state_unchanged():
    view = MolView()
    entry = {"selection": "all", "type": "cartoon"}
    view.set_representations(entry)
    expected = view._representations.copy()
    invalid = [
        ("cartoon", "dictionary or a list"),
        ([("cartoon", "all")], "tuple"),
        ({"type": "cartoon"}, "selection"),
        ({"selection": None, "type": "cartoon"}, "[Ss]election"),
        ({"selection": {}, "type": "cartoon"}, "empty"),
        ({**entry, "colour": "red"}, "colour"),
    ]
    for options, match in [
        ({"type": "cartoons"}, "type"),
        ({"opacity": 1.1}, "opacity"),
        ({"opacity": float("nan")}, "opacity"),
        ({"opacity": True}, "opacity"),
        ({"color": "#ff000080"}, "Colors"),
        ({"color": "rgb(256, 0, 0)"}, "Colors"),
        ({"color": 0x1000000}, "Color"),
        ({"color": True}, "Colors"),
        ({"color": "#ffffff", "color_theme": "chain-id"}, "color_theme"),
        ({"color_theme": "ccupancy"}, "ccupancy"),
        ({"params": []}, "params"),
        ({"params": {"typeParams": []}}, "typeParams"),
        ({"params": {"typeParams": None}}, "typeParams"),
        ({"carbon_color": "green", "params": {"colorParams": None}}, "colorParams"),
        ({"params": {"typeParams": {"sizefactor": 1}}}, "sizefactor"),
        # Options of a theme other than the one shown: chain-id, uniform, physical.
        ({"params": {"colorParams": {"domain": [0, 1]}}}, "chain-id"),
        ({"color": "red", "params": {"colorParams": {"domain": [0, 1]}}}, "uniform"),
        (
            {"params": {"size": "physical", "sizeParams": {"bfactorFactor": 1}}},
            "physical",
        ),
        ({"params": {"size": "uncertanty"}}, "uncertanty"),
        ({"color": "red", "carbon_color": "blue"}, "carbon_color"),
        ({"color_theme": "chain-id", "carbon_color": "blue"}, "carbon_color"),
        ({"color": "red", "color_domain": [0, 1]}, "color_domain"),
        ({"color_theme": "chain-id", "color_domain": [0, 1]}, "color_domain"),
        ({"color_theme": "uncertainty", "color_domain": [5, 1]}, "color_domain"),
        ({"color_theme": "uncertainty", "color_domain": [1]}, "color_domain"),
    ]:
        invalid.append(({**entry, **options}, match))
    for data, match in invalid:
        with pytest.raises((TypeError, ValueError), match=match):
            view.set_representations(data)
    with pytest.raises(TypeError, match="keep_defaults"):
        view.set_representations([], keep_defaults=1)
    assert view._representations == expected
