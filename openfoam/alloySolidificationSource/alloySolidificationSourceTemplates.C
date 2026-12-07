#include "fvMatrices.H"
#include "fvcDdt.H"

template<class RhoFieldType>
void Foam::fv::alloySolidificationSource::apply
(
    const RhoFieldType& rho,
    fvMatrix<scalar>& eqn
)
{
    const volScalarField Cp(this->Cp());

    update(Cp);

    dimensionedScalar L("L", dimEnergy/dimMass, L_);

    if (eqn.psi().dimensions() == dimTemperature)
    {
        eqn -= L/Cp*(fvc::ddt(rho, alpha1_));
    }
    else
    {
        eqn -= L*(fvc::ddt(rho, alpha1_));
    }
}
