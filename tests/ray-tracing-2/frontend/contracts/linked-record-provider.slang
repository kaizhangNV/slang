//TEST_IGNORE_FILE:

struct Material { uint value; }

#if defined(BUFFER_RECORD)
export struct LinkedRecord = ConstantBuffer<Material>;
#else
export struct LinkedRecord = Material;
#endif
