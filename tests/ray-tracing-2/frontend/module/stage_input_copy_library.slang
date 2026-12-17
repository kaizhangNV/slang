import slang.raytracing.portable;

namespace input_copy
{
public struct Payload { uint value; }
public struct Record { uint value; }

public struct Context : rt::IPayloadContext
{
    public typealias AS = rt::AccelerationStructure;
    public typealias Payload = input_copy::Payload;
    public typealias Record = input_copy::Record;
}

[require(portable_miss)]
public void updatePayload(in rt::MissInput<Context> input)
{
    rt::MissInput<Context> local = input;
    let copiedAgain = local;
    // Saving and reimporting this module must preserve copies of the same supplied view.
    copiedAgain.payload.value += copiedAgain.record.value;
}
}
