using UnityEngine;

#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
using UnityEngine.InputSystem;
#endif

public static class ARInputCompat
{
    public static float ScrollY
    {
        get
        {
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
            var m = Mouse.current;
            return m != null ? m.scroll.ReadValue().y / 120f : 0f;
#else
            return Input.mouseScrollDelta.y;
#endif
        }
    }

    public static Vector2 MousePosition
    {
        get
        {
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
            return Mouse.current != null ? Mouse.current.position.ReadValue() : Vector2.zero;
#else
            return Input.mousePosition;
#endif
        }
    }

    public static bool MouseLeftDown =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Mouse.current?.leftButton.wasPressedThisFrame ?? false;
#else
        Input.GetMouseButtonDown(0);
#endif

    public static bool MouseLeftUp =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Mouse.current?.leftButton.wasReleasedThisFrame ?? false;
#else
        Input.GetMouseButtonUp(0);
#endif

    public static bool MouseLeftHeld =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Mouse.current?.leftButton.isPressed ?? false;
#else
        Input.GetMouseButton(0);
#endif

    public static bool PlusHeld =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Keyboard.current != null &&
        (Keyboard.current.equalsKey.isPressed || Keyboard.current.numpadPlusKey.isPressed);
#else
        Input.GetKey(KeyCode.Equals) || Input.GetKey(KeyCode.KeypadPlus);
#endif

    public static bool MinusHeld =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Keyboard.current != null &&
        (Keyboard.current.minusKey.isPressed || Keyboard.current.numpadMinusKey.isPressed);
#else
        Input.GetKey(KeyCode.Minus) || Input.GetKey(KeyCode.KeypadMinus);
#endif

    public static bool MPressed =>
#if ENABLE_INPUT_SYSTEM && !ENABLE_LEGACY_INPUT_MANAGER
        Keyboard.current?.mKey.wasPressedThisFrame ?? false;
#else
        Input.GetKeyDown(KeyCode.M);
#endif
}
