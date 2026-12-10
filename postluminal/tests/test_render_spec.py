from postluminal.render_spec import CREATE_SIZE, SIZES, create_spec_for, render_spec_for


def test_same_seed_same_spec():
    assert render_spec_for(7, True) == render_spec_for(7, True)


def test_times_fall_in_their_bands_and_are_not_round():
    for seed in range(200):
        t1, t2, t3 = render_spec_for(seed, False).times
        assert 0.3 <= t1 < 1.5 and 1.5 <= t2 < 4.0 and 4.0 <= t3 < 9.0
        assert all(t != round(t) for t in (t1, t2, t3))


def test_frame_keys_without_mouse():
    keys = render_spec_for(1, False).frame_keys()
    assert len(keys) == len(SIZES) * 3
    assert all(k.mouse == (0.0, 0.0, 0.0, 0.0) for k in keys)
    assert [(k.width, k.height) for k in keys[:3]] == [SIZES[0]] * 3


def test_frame_keys_with_mouse_are_in_bounds():
    keys = render_spec_for(3, True).frame_keys()
    assert len(keys) == len(SIZES) * 2 * 3
    for k in keys:
        x, y, z, w = k.mouse
        assert 0 < x < k.width and 0 < y < k.height and (z, w) == (x, y)


def test_create_spec_has_one_size_and_render_spec_times_and_mouse():
    base, spec = render_spec_for(500_017, True), create_spec_for(500_017, True)
    assert spec.sizes == (CREATE_SIZE,) == ((640, 360),)
    assert spec.times == base.times and spec.mouse_fracs == base.mouse_fracs
